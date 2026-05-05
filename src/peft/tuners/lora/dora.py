# Copyright 2024-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from peft.utils.integrations import dequantize_module_weight, gather_params_ctx
from peft.utils.other import transpose


class DoraLinearLayer(nn.Module):
    def __init__(
        self,
        fan_in_fan_out,
        use_temporal: bool = False,
        temporal_hidden_dim: int = 32,
        in_features: int = None,
        out_features: int = None,
        use_cross_view: bool = False,
        use_bottleneck_mixer: bool = False,
        bottleneck_mixer_hidden_dim: int = 32,
        use_bottleneck_mixer_cross_view: bool = False,
        rank: int = None,
    ):
        super().__init__()
        self.fan_in_fan_out = fan_in_fan_out
        self.use_temporal = use_temporal
        # Cross-view (magnitude gate) is only meaningful on top of the temporal gate.
        self.use_cross_view = bool(use_cross_view and use_temporal)
        # Bottleneck mixer modifies the rank-r LoRA path direction. Independent from
        # the magnitude gate. Cross-view variant feeds explicit geometric features
        # (per-token feature disparity and cosine similarity vs. partner view)
        # instead of raw partner concat, so the MLP gets correspondence signal directly.
        self.use_bottleneck_mixer = bool(use_bottleneck_mixer)
        self.use_bottleneck_mixer_cross_view = bool(
            use_bottleneck_mixer_cross_view and self.use_bottleneck_mixer
        )
        if use_temporal:
            if in_features is None or out_features is None:
                raise ValueError("Temporal DoRA requires in_features and out_features.")
            gate_in = (2 * in_features) if self.use_cross_view else in_features
            self.temporal_fc1 = nn.Linear(gate_in, temporal_hidden_dim)
            self.temporal_fc2 = nn.Linear(temporal_hidden_dim, out_features)
            # Zero-init the output projection so f(c_t) ≈ 0 at step 0,
            # i.e. m_t = m * (1 + 0) = m, reducing to vanilla DoRA.
            nn.init.zeros_(self.temporal_fc2.weight)
            nn.init.zeros_(self.temporal_fc2.bias)
        if self.use_bottleneck_mixer:
            if rank is None or rank <= 0:
                raise ValueError("Bottleneck mixer requires `rank` > 0.")
            # Cross-view input is [z_self, z_self - z_partner, cos_sim] = 2r + 1.
            mixer_in = (2 * rank + 1) if self.use_bottleneck_mixer_cross_view else rank
            self.mixer_fc1 = nn.Linear(mixer_in, bottleneck_mixer_hidden_dim)
            self.mixer_fc2 = nn.Linear(bottleneck_mixer_hidden_dim, rank)
            # Zero-init fc2 so the residual delta is 0 at step 0; reduces to vanilla DoRA.
            nn.init.zeros_(self.mixer_fc2.weight)
            nn.init.zeros_(self.mixer_fc2.bias)

    def _compute_temporal_gate(self, x: torch.Tensor) -> torch.Tensor:
        # Pool over all dims between batch (0) and feature (-1).
        # x: [B, ..., D_in] -> c: [B, D_in]; x: [B, D_in] -> c: [B, D_in].
        if x.dim() > 2:
            c = x.mean(dim=tuple(range(1, x.dim() - 1)))
        else:
            c = x
        c = c.to(self.temporal_fc1.weight.dtype)
        if self.use_cross_view:
            # Stacked-batch encoder convention from CroCo/DUSt3R: the input passed
            # to a per-image encoder layer is torch.cat((view1, view2), dim=0). So
            # rows [:half] are view1, rows [half:] are view2 of the SAME pair index.
            # Partner-of-row-i is row (i + half) mod B. Equivalent to swapping halves.
            B = c.shape[0]
            if B % 2 == 0 and B >= 2:
                half = B // 2
                c_partner = torch.cat([c[half:], c[:half]], dim=0)
            else:
                # Non-paired batch (e.g. odd-size or single-view eval): partner = self,
                # so concat is just (c, c). Gate degrades to self-context, no breakage.
                c_partner = c
            c = torch.cat([c, c_partner], dim=-1)
        h = F.gelu(self.temporal_fc1(c))
        gate = torch.tanh(self.temporal_fc2(h))  # [B, out_features], bounded in (-1, 1)
        return gate

    def get_weight_norm(self, weight, lora_weight, scaling) -> torch.Tensor:
        # calculate L2 norm of weight matrix, column-wise
        weight = transpose(weight, self.fan_in_fan_out)
        weight = weight + scaling * lora_weight
        weight_norm = torch.linalg.norm(weight, dim=1).to(weight.dtype)
        return weight_norm

    def update_layer(self, *, base_layer, lora_A, lora_B, scaling, place_on_cpu=False) -> None:
        # temporarily convert fp16 to fp32, as fp16 can cause trouble on CPU with PyTorch < 2.2
        dtype_is_fp16 = lora_A.dtype == torch.float16
        if dtype_is_fp16:
            lora_A = lora_A.float()
            lora_B = lora_B.float()

        with gather_params_ctx(base_layer.parameters()):
            if base_layer.__class__.__name__ == "Linear4bit":
                # We have to create a copy of the base layer, otherwise, FSDP will throw an error. 8bit does not work
                # yet because Int8Params cannot be correctly deep-copied (attributes vanish)
                base_layer = deepcopy(base_layer)

            weight = dequantize_module_weight(base_layer)
            if weight.data.ndim >= 3:  # For handling LoRAs applied to Conv layers.
                r = lora_A.shape[0]
                lora_weight = torch.mm(lora_B.view([-1, r]), lora_A.view([r, -1]))
                lora_weight = lora_weight.reshape(weight.shape)
            else:
                lora_weight = lora_B @ lora_A

            if dtype_is_fp16:
                lora_weight = lora_weight.half()
            weight_norm = self.get_weight_norm(weight.to(lora_A.device), lora_weight, scaling)

        if place_on_cpu:
            weight_norm = weight_norm.to("cpu")
        self.weight = nn.Parameter(weight_norm, requires_grad=True)

    def forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None):
        """
        For DoRA, calculate the extra output from LoRA with DoRA applied. This should be added on top of the base layer
        output.
        """
        # Don't use `lora_weight = lora_B.weight @ lora_A.weight` because this causes errors with FSDP. Instead,
        # calculate the same but using forward.
        x_eye = torch.eye(lora_A.weight.shape[1], device=lora_A.weight.device, dtype=x.dtype)
        lora_weight = lora_B(lora_A(x_eye)).T

        magnitude = self.weight
        weight = dequantize_module_weight(base_layer)
        weight = weight.to(x.dtype)
        weight_norm = self.get_weight_norm(weight, lora_weight.detach(), scaling)
        # see section 4.3 of DoRA (https://huggingface.co/papers/2402.09353)
        # "[...] we suggest treating ||V +∆V ||_c in
        # Eq. (5) as a constant, thereby detaching it from the gradient
        # graph. This means that while ||V + ∆V ||_c dynamically
        # reflects the updates of ∆V , it won’t receive any gradient
        # during backpropagation"
        weight_norm = weight_norm.detach()
        mag_norm_scale = (magnitude / weight_norm).view(1, -1)

        if self.use_temporal:
            # m_t = m * (1 + tanh(f(c_t))). Gate is per-sample, per-output-channel.
            gate = self._compute_temporal_gate(x).to(mag_norm_scale.dtype)
            # Reshape mag_norm_scale to broadcast over middle (e.g. token) dims:
            # base_result: [B, ..., D_out] -> mag shape: [B, 1, ..., 1, D_out]
            mid_dims = max(0, x.dim() - 2)
            mag_norm_scale = mag_norm_scale.view(1, *([1] * mid_dims), -1)
            gate = gate.view(gate.shape[0], *([1] * mid_dims), gate.shape[-1])
            mag_norm_scale = mag_norm_scale * (1.0 + gate)

        if self.use_bottleneck_mixer:
            # Bottleneck mixer: MLP over rank-r LoRA activations. Adds a residual delta
            # to z = lora_A(x) before lora_B. fc2 is zero-init so step-0 == vanilla DoRA.
            # Cross-view variant feeds explicit geometric features per token instead of
            # raw partner concat: disparity (z_self - z_partner) and cosine similarity.
            z = lora_A(x)  # [B, ..., r]
            if self.use_bottleneck_mixer_cross_view:
                # Stacked-batch convention: rows [:half] = view1, [half:] = view2.
                B2 = z.shape[0]
                if B2 % 2 == 0 and B2 >= 2:
                    half = B2 // 2
                    z_partner = torch.cat([z[half:], z[:half]], dim=0)
                else:
                    # Non-paired batch (e.g. odd-size or eval). Partner = self,
                    # so disparity collapses to 0 and similarity to ~1: the MLP
                    # sees constant geometric features and degrades to self-only.
                    z_partner = z
                # Explicit geometric features at the rank-r LoRA bottleneck:
                #   diff = z_self - z_partner   per-token feature disparity vector
                #   sim  = cos(z_self, z_partner) per-token view-consistency scalar
                # Disparity hands the MLP "what differs across views"; similarity
                # is a bounded alignment channel it cannot recover from concat.
                # Keep z_self alongside so the raw activation is still available.
                diff = z - z_partner
                sim = F.cosine_similarity(z, z_partner, dim=-1, eps=1e-6).unsqueeze(-1)
                zc = torch.cat([z, diff, sim], dim=-1).to(self.mixer_fc1.weight.dtype)
            else:
                zc = z.to(self.mixer_fc1.weight.dtype)
            h = F.gelu(self.mixer_fc1(zc))
            delta = self.mixer_fc2(h).to(z.dtype)
            z = z + delta
            lora_result = lora_B(z)
        else:
            lora_result = lora_B(lora_A(x))

        bias = None
        if base_result is not None:
            bias = base_layer.bias
            if bias is not None:
                base_result = base_result - bias
        else:
            base_result = F.linear(x, transpose(weight, self.fan_in_fan_out))

        result_dora = (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling

        return result_dora

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "lora.dora." + rep


class SplitNormDoraLinearLayer(DoraLinearLayer):
    """DoRA layer with per-column learnable gamma for SplitNorm-DoRA.

    For fused layers (e.g., QKV where out_features = N * in_features),
    each output chunk gets its own gamma vector over in_features.
    For non-fused layers, a single gamma is used.

    gamma scales the weight matrix column-wise (equivalently, scales input
    features) before computing the direction normalization:

        W' = m * (V+ΔV)·diag(γ) / ||(V+ΔV)·diag(γ)||_row
    """

    def __init__(self, fan_in_fan_out, in_features, out_features):
        super().__init__(fan_in_fan_out)
        self.sn_in_features = in_features
        self.sn_out_features = out_features

        # Auto-detect fused layers (e.g., QKV: out = 3 * in)
        if out_features > in_features and out_features % in_features == 0:
            self.num_chunks = out_features // in_features
        else:
            self.num_chunks = 1
        self.chunk_size = out_features // self.num_chunks

        # Per-chunk per-column gamma: each gamma in R^{in_features}, init to 1.0
        self.gammas = nn.ParameterList([
            nn.Parameter(torch.ones(in_features))
            for _ in range(self.num_chunks)
        ])

    def get_weight_norm(self, weight, lora_weight, scaling) -> torch.Tensor:
        """Column-wise L2 norm with per-chunk gamma applied to columns."""
        weight = transpose(weight, self.fan_in_fan_out)
        weight = weight + scaling * lora_weight

        if self.num_chunks > 1:
            chunks = weight.split(self.chunk_size, dim=0)
            norms = []
            for i, chunk in enumerate(chunks):
                chunk_gamma = chunk * self.gammas[i].to(chunk.device).unsqueeze(0)
                norms.append(torch.linalg.norm(chunk_gamma, dim=1))
            weight_norm = torch.cat(norms)
        else:
            weight_gamma = weight * self.gammas[0].to(weight.device).unsqueeze(0)
            weight_norm = torch.linalg.norm(weight_gamma, dim=1)

        return weight_norm.to(weight.dtype)

    def forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None):
        """
        SplitNorm DoRA forward with per-column gamma.

        Returns the COMPLETE output (not a diff from base_result).
        The calling variant must replace result rather than adding to it.
        """
        # Compute lora_weight for norm (using eye trick, same as parent)
        x_eye = torch.eye(lora_A.weight.shape[1], device=lora_A.weight.device, dtype=x.dtype)
        lora_weight = lora_B(lora_A(x_eye)).T

        magnitude = self.weight
        weight = dequantize_module_weight(base_layer)
        weight = weight.to(x.dtype)
        weight_norm = self.get_weight_norm(weight, lora_weight.detach(), scaling)
        # see section 4.3 of DoRA (https://huggingface.co/papers/2402.09353)
        weight_norm = weight_norm.detach()
        mag_norm_scale = (magnitude / weight_norm).view(1, -1)

        # Compute base and LoRA with per-chunk gamma-scaled input
        weight_t = transpose(weight, self.fan_in_fan_out)  # [out, in]

        if self.num_chunks > 1:
            W_chunks = weight_t.split(self.chunk_size, dim=0)
            B_weight_chunks = lora_B.weight.split(self.chunk_size, dim=0)

            base_parts = []
            lora_parts = []
            for i, (W_i, B_i) in enumerate(zip(W_chunks, B_weight_chunks)):
                x_gamma = x * self.gammas[i].to(x.device)
                base_parts.append(F.linear(x_gamma, W_i))
                lora_parts.append(F.linear(lora_A(x_gamma), B_i))

            base_result_gamma = torch.cat(base_parts, dim=-1)
            lora_result_gamma = torch.cat(lora_parts, dim=-1)
        else:
            x_gamma = x * self.gammas[0].to(x.device)
            base_result_gamma = F.linear(x_gamma, weight_t)
            lora_result_gamma = lora_B(lora_A(x_gamma))

        # Full DoRA: m/||W_gamma|| * (base_gamma + scaling * lora_gamma) + bias
        full_result = mag_norm_scale * (base_result_gamma + lora_result_gamma * scaling)

        bias = getattr(base_layer, 'bias', None)
        if bias is not None:
            full_result = full_result + bias

        return full_result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "lora.dora.split_norm." + rep


class DoraEmbeddingLayer(DoraLinearLayer):
    def forward(self, x, *, lora_A, lora_B, scaling, base_layer, embed_fn):
        """
        For DoRA, calculate the extra output from LoRA with DoRA applied. This should be added on top of the base layer
        output.
        """
        lora_weight = (lora_A @ lora_B).T
        magnitude = self.weight
        weight = base_layer.weight
        weight_norm = self.get_weight_norm(weight, lora_weight.detach(), scaling)
        # see section 4.3 of DoRA (https://huggingface.co/papers/2402.09353)
        # "[...] we suggest treating ||V +∆V ||_c in
        # Eq. (5) as a constant, thereby detaching it from the gradient
        # graph. This means that while ||V + ∆V ||_c dynamically
        # reflects the updates of ∆V , it won’t receive any gradient
        # during backpropagation"
        weight_norm = weight_norm.detach()
        mag_norm_scale = magnitude / weight_norm
        result_dora = mag_norm_scale * (embed_fn(x, lora_A) @ lora_B) * scaling
        return mag_norm_scale, result_dora

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "lora.dora." + rep


class _DoraConvNdLayer(DoraLinearLayer):
    def get_weight_norm(self, weight, lora_weight, scaling) -> torch.Tensor:
        # calculate L2 norm of weight matrix, column-wise
        weight = weight + scaling * lora_weight
        # the following is needed to have compatibility with the 4/5D weight tensors of Conv2D/3D
        dim = tuple(range(1, weight.dim()))
        weight_norm = weight.norm(p=2, dim=dim, keepdim=True).transpose(1, 0)
        return weight_norm

    def forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None):
        """
        For DoRA, calculate the extra output from LoRA with DoRA applied. This should be added on top of the base layer
        output.
        """
        weight = base_layer.weight
        r = lora_A.weight.shape[0]
        lora_weight = torch.mm(lora_B.weight.view([-1, r]), lora_A.weight.view([r, -1]))
        lora_weight = lora_weight.reshape(weight.shape)
        magnitude = self.weight
        weight_norm = self.get_weight_norm(weight, lora_weight.detach(), scaling)
        # see section 4.3 of DoRA (https://huggingface.co/papers/2402.09353)
        # "[...] we suggest treating ||V +∆V ||_c in
        # Eq. (5) as a constant, thereby detaching it from the gradient
        # graph. This means that while ||V + ∆V ||_c dynamically
        # reflects the updates of ∆V , it won’t receive any gradient
        # during backpropagation"
        weight_norm = weight_norm.detach()
        mag_norm_scale = magnitude / weight_norm

        if base_result is None:
            base_result = self.conv_fn(
                x,
                weight,
                bias=None,
                stride=base_layer.stride,
                padding=base_layer.padding,
                dilation=base_layer.dilation,
                groups=base_layer.groups,
            )
        else:
            bias = base_layer.bias
            if bias is not None:
                # reshape bias to (1, -1, 1, ...)
                bias_shape = (1, -1) + (1,) * (base_result.dim() - 2)
                base_result = base_result - bias.view(*bias_shape)

        result_dora = (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_B(lora_A(x)) * scaling
        return result_dora

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "lora.dora." + rep


class DoraConv1dLayer(_DoraConvNdLayer):
    def __init__(self, fan_in_fan_out):
        super().__init__(fan_in_fan_out)
        self.conv_fn = F.conv1d


class DoraConv2dLayer(_DoraConvNdLayer):
    def __init__(self, fan_in_fan_out):
        super().__init__(fan_in_fan_out)
        self.conv_fn = F.conv2d


class DoraConv3dLayer(_DoraConvNdLayer):
    def __init__(self, fan_in_fan_out):
        super().__init__(fan_in_fan_out)
        self.conv_fn = F.conv3d
