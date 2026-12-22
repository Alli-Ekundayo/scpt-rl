"""SCPT transformer: sparse coupled placement policy.

Cross-attention over grid cells (queries) and placed components (keys/values).

Why cross-attention instead of self-attention over a merged sequence?
- Grid cells (L) are roughly fixed per step; placed components (P) grow
  monotonically across the episode. Self-attention over the merged
  sequence would need padding + type embeddings and compute attention
  within the grid-cell block that carries no signal.
- Cross-attention matches the problem asymmetry: "where should c* go" is
  a query-to-context lookup.

"Sparse" refers to K/V being only over *placed* components, not all N.
"Coupled" refers to the live-pair features encoding net connectivity
between c* and each placed component.

Output: logits over all H*W grid cells. Illegal cells get `-inf` BEFORE
the Categorical is constructed upstream, matching the PolicyNetwork
convention in the spec.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


class SCPTPolicy(nn.Module):
    """Sparse Coupled Placement Transformer.

    Args:
        d: hidden dimension for queries, keys, values, and output.
        pair_dim: dimension of the live-pair feature vector per placed
            component (14 in the spec).
        n_heads: number of cross-attention heads.
        n_layers: number of cross-attention layers.
        grid_spatial_dim: number of raw coordinate dims per grid cell (2).
            Coordinates are board-normalised and Fourier-encoded internally.
        n_freq: number of Fourier frequency bands per coordinate.
        min_length_scale / max_length_scale: initial range (in normalised
            board units) of the per-head distance-attention length scales.
    """
    def __init__(
        self,
        d: int = 256,
        pair_dim: int = 14,
        n_heads: int = 8,
        n_layers: int = 4,
        grid_spatial_dim: int = 2,
        max_query_tokens: int | None = 4096,
        max_grid_chunk: int | None = None,
        n_freq: int = 8,
        min_length_scale: float = 0.03,
        max_length_scale: float = 1.0,
        n_rotations: int = 1,
        use_null_slot: bool = True,
        use_distance_bias: bool = True,
        use_pair_features: bool = True,
        use_hpwl_potential: bool = False,
    ):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.grid_spatial_dim = grid_spatial_dim
        self.n_freq = n_freq
        self.n_rotations = max(1, int(n_rotations))
        self.max_query_tokens = max_grid_chunk if max_grid_chunk is not None else max_query_tokens
        self.use_null_slot = bool(use_null_slot)
        self.use_distance_bias = bool(use_distance_bias)
        self.use_pair_features = bool(use_pair_features)
        self.use_hpwl_potential = bool(use_hpwl_potential)

        # Spatial encoding: raw board coordinates (mm) are normalised per board
        # to [-1, 1] (isotropic, so distances are preserved) and expanded with
        # Fourier features.  Feeding raw mm into a single Linear layer only lets
        # the policy express smooth ramps across the board; Fourier features let
        # it represent sharp, localised preferences ("put c* *here*").
        self.pos_dim = grid_spatial_dim * (1 + 2 * n_freq)
        self.register_buffer(
            "freq_bands", (2.0 ** torch.arange(n_freq, dtype=torch.float32)) * torch.pi,
            persistent=False,
        )

        # Project query-side inputs to d: concat(z_star, pos_enc(cell)).
        self.query_proj = nn.Linear(d + self.pos_dim, d)

        # Project key/value-side inputs to d:
        # concat(z_placed, f_pair, pos_enc(placed_xy)) per placed component.
        self.kv_proj = nn.Linear(d + pair_dim + self.pos_dim, d * 2)  # outputs K and V concatenated

        # Cross-attention layers.
        self.attn_layers = nn.ModuleList([
            _CrossAttentionLayer(d=d, n_heads=n_heads)
            for _ in range(n_layers)
        ])

        # Final projection to logits over (grid cell × discrete rotations).
        # Predicting all `n_rotations` orientations from the shared cross-attention
        # cell embedding costs ~0 extra FLOPs compared to 1 orientation.
        self.logit_head = nn.Linear(d, self.n_rotations)

        # Optional physics-informed wirelength potential: injects exact normalized
        # per-action ΔHPWL(r, y, x) into both cell query embeddings and a
        # component-conditioned energy residual `-β(z*) · ΔHPWL_norm(r, y, x)`.
        if self.use_hpwl_potential:
            self.hpwl_query_proj: nn.Linear | None = nn.Linear(self.n_rotations, d)
            nn.init.zeros_(self.hpwl_query_proj.weight)
            nn.init.zeros_(self.hpwl_query_proj.bias)
            self.hpwl_beta_head: nn.Linear | None = nn.Linear(d, 1)
            nn.init.normal_(self.hpwl_beta_head.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hpwl_beta_head.bias, 0.5)
        else:
            self.hpwl_query_proj = None
            self.hpwl_beta_head = None

        # Learnable "null" key/value.  It is used as the only context when
        # P = 0 and is ALWAYS appended to the placed-component context
        # otherwise.  Because softmax attention normalises over keys, without a
        # null slot a cell far from every placed component would still put all
        # its attention mass on the nearest one, and the absolute distance
        # information would be lost.  The null key absorbs the mass instead.
        self.empty_context_k = nn.Parameter(torch.randn(d) * 0.02)
        self.empty_context_v = nn.Parameter(torch.randn(d) * 0.02)

        # Distance-aware attention bias (per head):
        #     bias_h(cell, j) = -alpha_h * ||xy_cell - xy_j||^2   (normalised units)
        # alpha_h = softplus(raw_h) >= 0 is learnable, initialised to a spread
        # of length scales so different heads look at different neighbourhood
        # radii.  A head can learn alpha -> 0 to ignore distance entirely.
        # The null key gets a learnable per-head bias instead.
        length_scales = torch.logspace(
            torch.log10(torch.tensor(min_length_scale)),
            torch.log10(torch.tensor(max_length_scale)),
            n_heads,
        )
        alpha0 = 1.0 / (2.0 * length_scales ** 2)
        # Exact, overflow-free inverse of softplus(x) = log(1 + exp(x)) for alpha0 > 0.
        self.dist_alpha_raw = nn.Parameter(alpha0 + torch.log(-torch.expm1(-alpha0)))
        self.null_bias = nn.Parameter(torch.zeros(n_heads))

    # ------------------------------------------------------------------
    # Spatial helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _board_frame(
        grid_xy: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample (center, scale) so that legal grid cells map into [-1, 1].

        grid_xy: (B, L, 2).  action_mask: optional (B, R*L) float (>0.5 = legal).
        Returns center (B, 1, 2) and scale (B, 1, 1).
        The scale is isotropic (max half-extent over both axes) so that
        Euclidean distances in normalised space are proportional to mm.
        Computing the frame over legal cells only ensures that masked/illegal
        cell coordinates never perturb legal-cell logits.
        """
        if action_mask is None:
            lo = grid_xy.amin(dim=1, keepdim=True)
            hi = grid_xy.amax(dim=1, keepdim=True)
        else:
            B, L = grid_xy.shape[:2]
            if action_mask.shape[1] != L and L > 0 and action_mask.shape[1] % L == 0:
                R = action_mask.shape[1] // L
                legal = (action_mask.view(B, R, L) > 0.5).any(dim=1).unsqueeze(-1)  # (B, L, 1)
            else:
                legal = (action_mask > 0.5).unsqueeze(-1)  # (B, L, 1)
            any_legal = legal.any(dim=1, keepdim=True)  # (B, 1, 1)
            inf = torch.tensor(float("inf"), dtype=grid_xy.dtype, device=grid_xy.device)
            lo = torch.where(legal, grid_xy, inf).amin(dim=1, keepdim=True)
            hi = torch.where(legal, grid_xy, -inf).amax(dim=1, keepdim=True)
            zero = torch.zeros_like(lo)
            lo = torch.where(any_legal, lo, zero)
            hi = torch.where(any_legal, hi, zero)
        center = (lo + hi) / 2.0
        scale = ((hi - lo) / 2.0).amax(dim=-1, keepdim=True).clamp(min=1e-3)
        return center, scale

    def _pos_enc(self, xy_norm: torch.Tensor) -> torch.Tensor:
        """Fourier features of normalised coordinates. (..., 2) -> (..., pos_dim)."""
        proj = xy_norm.unsqueeze(-1) * self.freq_bands  # (..., 2, F)
        enc = torch.cat([proj.sin(), proj.cos()], dim=-1).flatten(-2)  # (..., 4F)
        return torch.cat([xy_norm, enc], dim=-1)

    def _dist_bias(self, cell_xy: torch.Tensor, ctx_xy: torch.Tensor, ctx_pad: torch.Tensor | None) -> torch.Tensor:
        """Additive attention bias (B, heads, Lc, P [+1 if null slot])"""
        alpha = F.softplus(self.dist_alpha_raw)  # (heads,)
        d2 = (cell_xy.unsqueeze(2) - ctx_xy.unsqueeze(1)).pow(2).sum(-1)  # (B, Lc, P)
        bias = -alpha.view(1, -1, 1, 1) * d2.unsqueeze(1)  # (B, heads, Lc, P)
        if ctx_pad is not None:
            bias = bias.masked_fill(ctx_pad[:, None, None, :], float("-inf"))
        if not self.use_null_slot:
            return bias
        B, Hh, Lc, _ = bias.shape
        null = self.null_bias.view(1, -1, 1, 1).expand(B, Hh, Lc, 1)
        return torch.cat([bias, null], dim=-1)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Backward compatibility: legacy checkpoints have a single 'empty_context'
        # parameter rather than distinct 'empty_context_k' and 'empty_context_v'.
        old_key = prefix + "empty_context"
        if old_key in state_dict:
            old_val = state_dict.pop(old_key)
            if (prefix + "empty_context_k") not in state_dict:
                state_dict[prefix + "empty_context_k"] = old_val.clone()
            if (prefix + "empty_context_v") not in state_dict:
                state_dict[prefix + "empty_context_v"] = old_val.clone()

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        z_star,
        Z_placed,
        F_pair,
        grid_xy,
        action_mask,
        kv_mask=None,
        placed_xy=None,
        hpwl_map=None,
    ):
        """Compute logits over grid cells.

        Supports both single-sample and batched inputs:
        - Single: z_star (d,), Z_placed (P, d), grid_xy (L, 2), action_mask (L,)
        - Batched: z_star (B, d), Z_placed (B, P, d), grid_xy (B, L, 2), action_mask (B, L)

        Args:
            z_star: (d,) embedding of the active component from GNN encoder.
            Z_placed: (P, d) embeddings of placed components.
            F_pair: (P, pair_dim) live pair features between c* and each placed.
            grid_xy: (L, 2) board coordinates (mm) of each grid cell.  Normalised
                internally per board, so callers pass raw env coordinates.
            action_mask: (L,) float mask: 1.0 = legal, 0.0 = illegal.
            kv_mask: optional (B, P) bool; True = padding in Z_placed/F_pair to ignore.
            placed_xy: optional (P, 2) board coordinates (mm) of the placed
                components, in the same frame as grid_xy.  Enables the
                distance-aware attention bias.  When omitted the policy still
                works but cannot relate cells to placed-component locations.
            hpwl_map: optional (R*L,) or (B, R*L) normalized per-action ΔHPWL
                potential map (used when ``use_hpwl_potential=True``).

        Returns:
            logits: (L,) — logits over grid cells. Illegal cells get -inf.
        """
        # Auto-batch single-sample inputs
        unbatched = z_star.dim() == 1
        if unbatched:
            result = self.forward(
                z_star.unsqueeze(0), Z_placed.unsqueeze(0), F_pair.unsqueeze(0),
                grid_xy.unsqueeze(0), action_mask.unsqueeze(0), kv_mask=kv_mask,
                placed_xy=placed_xy.unsqueeze(0) if placed_xy is not None else None,
                hpwl_map=hpwl_map.unsqueeze(0) if hpwl_map is not None else None,
            )
            return result.squeeze(0)

        B = z_star.shape[0]
        L = grid_xy.shape[1]
        P = Z_placed.shape[1]
        grid_xy = grid_xy.to(dtype=z_star.dtype)

        # Board-normalised coordinates (computed over legal cells only).
        center, scale = self._board_frame(grid_xy, action_mask)
        cell_norm = (grid_xy - center) / scale  # (B, L, 2)

        null_k = self.empty_context_k.view(1, 1, -1).expand(B, 1, -1)
        null_v = self.empty_context_v.view(1, 1, -1).expand(B, 1, -1)

        if P == 0:
            K, V = null_k, null_v
            attn_kv_mask = None
            ctx_norm = None
        else:
            if placed_xy is not None:
                ctx_norm = (placed_xy.to(dtype=z_star.dtype) - center) / scale  # (B, P, 2)
                ctx_pos = self._pos_enc(ctx_norm)
            else:
                ctx_norm = None
                ctx_pos = Z_placed.new_zeros(B, P, self.pos_dim)
            f_pair_eff = F_pair if self.use_pair_features else torch.zeros_like(F_pair)
            kv_input = torch.cat([Z_placed, f_pair_eff, ctx_pos], dim=-1)
            KV = self.kv_proj(kv_input)
            K, V = KV.split(self.d, dim=-1)
            if self.use_null_slot:
                # Always append the null slot as the last key.
                K = torch.cat([K, null_k], dim=1)
                V = torch.cat([V, null_v], dim=1)
                if kv_mask is not None:
                    attn_kv_mask = torch.cat(
                        [kv_mask, torch.zeros(B, 1, dtype=torch.bool, device=kv_mask.device)], dim=1
                    )
                else:
                    attn_kv_mask = None
            else:
                attn_kv_mask = kv_mask

        def _bias_for(cell_chunk: torch.Tensor):
            if not self.use_distance_bias or ctx_norm is None:
                return None
            return self._dist_bias(cell_chunk, ctx_norm, kv_mask)

        R = self.n_rotations
        if action_mask.shape[1] != R * L:
            raise ValueError(
                f"action_mask length {action_mask.shape[1]} != n_rotations * L ({R} * {L})"
            )
        mask_3d = action_mask.view(B, R, L)

        use_pot = (
            self.use_hpwl_potential
            and hpwl_map is not None
            and self.hpwl_query_proj is not None
            and self.hpwl_beta_head is not None
            and hpwl_map.shape[1] == R * L
        )
        hpwl_3d = hpwl_map.view(B, R, L) if use_pot else None
        if use_pot:
            with torch.amp.autocast(device_type=z_star.device.type, enabled=False):
                beta = F.softplus(
                    F.linear(
                        z_star.float(),
                        self.hpwl_beta_head.weight.float(),
                        self.hpwl_beta_head.bias.float() if self.hpwl_beta_head.bias is not None else None,
                    )
                )  # (B, 1) >= 0
        else:
            beta = None

        def _run(q_in, m_in, cell_chunk, K_in, V_in, h_in=None):
            bias = _bias_for(cell_chunk)
            H_c = self.query_proj(q_in)
            if use_pot and h_in is not None:
                H_c = H_c + self.hpwl_query_proj(h_in.to(dtype=H_c.dtype))
            for layer in self.attn_layers:
                H_c = layer(H_c, K_in, V_in, kv_mask=attn_kv_mask, attn_bias=bias)
            # Compute final action logits strictly in fp32 (outside any bf16/fp16
            # autocast) so 7-bit bf16 mantissa truncation never creates spurious
            # exact logit ties on large grids.
            with torch.amp.autocast(device_type=H_c.device.type, enabled=False):
                l_c = F.linear(
                    H_c.float(),
                    self.logit_head.weight.float(),
                    self.logit_head.bias.float() if self.logit_head.bias is not None else None,
                )  # (B, Lc, R) float32
                if use_pot and h_in is not None and beta is not None:
                    l_c = l_c - beta.unsqueeze(1) * h_in.float()
                return l_c.masked_fill(m_in < 0.5, float("-inf"))

        # Chunk along L if total query tokens (B * L) exceeds max_query_tokens.
        # Queries only cross-attend to placed components (no inter-query
        # self-attention), so chunking along L is numerically exact.  With
        # autograd enabled each chunk is activation-checkpointed so peak memory
        # stays bounded to a single chunk.
        if self.max_query_tokens is not None and (B * L) > self.max_query_tokens:
            chunk_L = max(1, self.max_query_tokens // B)
        else:
            chunk_L = L
        use_cp = torch.is_grad_enabled() and chunk_L < L

        logits_chunks = []
        for start in range(0, L, chunk_L):
            end = min(start + chunk_L, L)
            cell_chunk = cell_norm[:, start:end]
            z_b = z_star.unsqueeze(1).expand(B, end - start, -1)
            q_in = torch.cat([z_b, self._pos_enc(cell_chunk)], dim=-1)
            # (B, Lc, R)
            m_in = mask_3d[:, :, start:end].transpose(1, 2)
            h_in = hpwl_3d[:, :, start:end].transpose(1, 2) if hpwl_3d is not None else None
            if use_cp:
                if h_in is not None:
                    l_chunk = checkpoint.checkpoint(
                        _run, q_in, m_in, cell_chunk, K, V, h_in, use_reentrant=False
                    )
                else:
                    l_chunk = checkpoint.checkpoint(
                        _run, q_in, m_in, cell_chunk, K, V, use_reentrant=False
                    )
            else:
                l_chunk = _run(q_in, m_in, cell_chunk, K, V, h_in)
            logits_chunks.append(l_chunk)
        logits_lr = torch.cat(logits_chunks, dim=1) if len(logits_chunks) > 1 else logits_chunks[0]
        # (B, L, R) -> (B, R, L) -> (B, R * L) matching env action = rot_idx * L + cell_idx
        return logits_lr.transpose(1, 2).reshape(B, R * L)


class _CrossAttentionLayer(nn.Module):
    """Single cross-attention layer with residual connection + LayerNorm."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0, f"d={d} must be divisible by n_heads={n_heads}"
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads

        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        # Tiny FFN after attention (standard transformer practice).
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Linear(d * 4, d),
        )

    def forward(self, Q, K, V, kv_mask=None, attn_bias=None):
        """Cross-attention: Q queries attend to K/V keys.
        
        Supports both unbatched (L, d) and batched (B, L, d) inputs.
        
        Args:
            Q: (B, L, d) query embeddings.
            K: (B, P, d) key embeddings.
            V: (B, P, d) value embeddings.
            kv_mask: optional (B, P) bool tensor; True = padding position to ignore.
            attn_bias: optional (B, heads, L, P) additive float bias (may contain
                -inf for ignored keys).  Takes precedence over kv_mask, which
                must already be folded into it by the caller.

        Note on LayerNorm placement:
            This layer uses post-LN style (original "Attention Is All You Need"
            convention): LayerNorm is applied *after* the residual addition.
            Post-LN is stable for up to n_layers ≈ 6; if depth is scaled beyond
            that, switch to pre-LN (apply norm to the residual branch input
            before the sub-layer) to improve gradient flow.
        """
        B, L, _ = Q.shape
        P = K.shape[1]
        Q_r = self.q_proj(Q).view(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K_r = self.k_proj(K).view(B, P, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V_r = self.v_proj(V).view(B, P, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        
        if attn_bias is not None:
            attn_mask = attn_bias.to(dtype=Q_r.dtype)
        elif kv_mask is not None:
            # kv_mask is (B, P) bool where True = padding position to ignore.
            # SDPA attn_mask takes (B, 1, 1, P) bool where False = mask out / ignore.
            attn_mask = ~kv_mask[:, None, None, :]
        else:
            attn_mask = None

        attn_out = F.scaled_dot_product_attention(Q_r, K_r, V_r, attn_mask=attn_mask)
        attn_out = attn_out.nan_to_num(0.0)
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, L, self.d)
        attn_out = self.out_proj(attn_out)
        
        # Post-LN residual: norm applied after the residual addition.
        H = self.norm1(Q + attn_out)
        # FFN residual (post-LN).
        H = self.norm2(H + self.ffn(H))
        return H
