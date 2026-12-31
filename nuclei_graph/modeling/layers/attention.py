import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor, nn
from torch.nn.attention.flex_attention import (
    BlockMask,
    flex_attention,
)

from nuclei_graph.modeling.layers.rope import RoPE


flex_attention = torch.compile(flex_attention, dynamic=True)


class RotarySparseAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        rotate_v: bool = False,
        context: str = "knn",
        use_rope: bool = True,
    ) -> None:
        """Initialize the attention module.

        Args:
            dim: Model dimension.
            num_heads: Number of attention heads.
            rotate_v: Also apply RoPE to V, not just Q/K, and rotate the output back
                by the query's position, so values carry relative positions. Used
                for the blank-token position/attention-only ablation.
            context: "knn" or "dense" attend via the block mask; "none" makes
                each nucleus attend only to itself (softmax over a single key
                is 1, so the output reduces to W_o W_v x — a per-nucleus MLP).
            use_rope: Apply RoPE to Q/K (and V if `rotate_v`).
        """
        super().__init__()

        assert dim % num_heads == 0
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.rotate_v = rotate_v
        self.context = context

        # QKV projection
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.rope = RoPE(self.head_dim) if use_rope else None

    def forward(self, x: Tensor, pos: Tensor, block_mask: BlockMask | None) -> Tensor:
        if self.context == "none":
            w_v = self.qkv.weight[2 * x.shape[-1] :]
            return self.wo(F.linear(x, w_v))

        q, k, v = rearrange(
            self.qkv(x), "b n (three h d) -> three b h n d", three=3, d=self.head_dim
        )

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
            if self.rotate_v:
                v = self.rope(v, pos)

        x_out = flex_attention(q, k, v, block_mask=block_mask)

        if isinstance(x_out, tuple):
            x_out = x_out[0]
        if self.rope is not None and self.rotate_v:
            x_out = self.rope.rotate(x_out, pos, inverse=True)
        x = rearrange(x_out, "b h n d -> b n (h d)")

        return self.wo(x)


class RelativePositionValueAttention(nn.Module):
    """Vector attention with relative-position info routed into V.

    Reference:
        "RoVE: Rotary Value Embeddings Attention for Relative Position-dependent Value Pathways" (https://arxiv.org/pdf/2606.11275)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden: int = 64,
        offset_scale: float = 1.0,
    ) -> None:
        """Initialize the attention module.

        Args:
            dim: Model dimension.
            num_heads: Number of attention heads.
            mlp_hidden: Hidden dimension of the MLP on the neighbor offsets.
            offset_scale: The offsets (µm) are divided by it before the MLP. The MLP's output
                grows with the offsets, so far neighbors would otherwise drown the values.
        """
        super().__init__()
        assert dim % num_heads == 0
        self.offset_scale = offset_scale
        self.head_dim = dim // num_heads
        self.num_heads = num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.rope = RoPE(self.head_dim)

        self.pos_mlp = nn.Sequential(
            nn.Linear(2, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, self.head_dim),
        )
        self.gate = nn.Linear(self.head_dim, self.head_dim, bias=False)

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        neighbor_idx: Tensor,
        neighbor_mask: Tensor,
    ) -> Tensor:
        b, n, _ = x.shape
        assert b == 1, "RelativePositionValueAttention assumes packed b=1 sequences"

        q, k, v = rearrange(
            self.qkv(x), "b n (three h d) -> three b h n d", three=3, d=self.head_dim
        )
        q = self.rope(q, pos)
        k = self.rope(k, pos)

        safe_idx = neighbor_idx.clamp(min=0)
        k_neighbors = k[:, :, safe_idx, :]
        v_neighbors = v[:, :, safe_idx, :]

        pos0 = pos[0]
        rel_pos = (pos0[safe_idx] - pos0.unsqueeze(1)) / self.offset_scale

        delta = self.gate(self.pos_mlp(rel_pos))
        delta = repeat(delta, "n k d -> 1 h n k d", h=self.num_heads)
        v_ij = v_neighbors + delta

        scores = torch.einsum("bhnd,bhnkd->bhnk", q, k_neighbors) / (self.head_dim**0.5)
        scores = scores.masked_fill(~neighbor_mask.view(1, 1, n, -1), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        out = torch.einsum("bhnk,bhnkd->bhnd", attn, v_ij)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.wo(out)


class NeighborMean(nn.Module):
    """GraphSAGE with the mean aggregator, in place of the attention.

    Every neighbor counts the same. Its offset from the nucleus is added to it as in the values
    of `RelativePositionValueAttention`, so what is missing is the attention weights, and
    tokens without content (positions only) still see where their neighbors lie.

    Reference:
        "Inductive Representation Learning on Large Graphs" (https://arxiv.org/abs/1706.02216)
    """

    def __init__(
        self, dim: int, mlp_hidden: int = 64, offset_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.offset_scale = offset_scale
        self.own = nn.Linear(dim, dim, bias=False)
        self.neighbors = nn.Linear(dim, dim, bias=False)
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(
        self, x: Tensor, pos: Tensor, neighbor_idx: Tensor, neighbor_mask: Tensor
    ) -> Tensor:
        n = x.shape[1]
        # the lists hold the nucleus itself, which has its own weights
        itself = torch.arange(n, device=x.device)[:, None]
        mask = (neighbor_mask & (neighbor_idx != itself)).unsqueeze(-1).to(x.dtype)
        safe_idx = neighbor_idx.clamp(min=0)
        offsets = (pos[0][safe_idx] - pos[0].unsqueeze(1)) / self.offset_scale
        gathered = (x[:, safe_idx] + self.pos_mlp(offsets)) * mask
        mean = gathered.sum(dim=2) / mask.sum(dim=1).clamp(min=1)
        return self.own(x) + self.neighbors(mean)


class NeighborMessages(nn.Module):
    """Message passing with an MLP on every neighbor, in place of the attention.

    The message of a neighbor is an MLP of its features together with its offset from the
    nucleus, and the messages are averaged, so every neighbor still counts the same. In
    `NeighborMean` the mean of (features + offset code) splits into the mean features and the
    mean offset code, and the layer cannot tell which neighbor lies where; here the
    nonlinearity before the mean pairs the two. The output layer of the MLP is applied after
    the mean, with which it commutes.

    Without `paired` a neighbor sends one message of its features and one of its offset, each
    through the nonlinearity by itself. The layer keeps the projection of the features and the
    nonlinearity before the mean, with the same weights to learn, but the mean splits again
    into one of the features and one of the offsets, and which neighbor lies where is lost as
    in `NeighborMean`. It is the control of what the pairing adds.

    Reference:
        "Neural Message Passing for Quantum Chemistry" (https://arxiv.org/abs/1704.01212)
    """

    def __init__(
        self,
        dim: int,
        mlp_hidden: int = 64,
        offset_scale: float = 1.0,
        paired: bool = True,
    ) -> None:
        super().__init__()
        self.offset_scale = offset_scale
        self.paired = paired
        self.own = nn.Linear(dim, dim, bias=False)
        self.features = nn.Linear(dim, dim, bias=False)
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, dim),
        )
        self.activation = nn.GELU()
        self.neighbors = nn.Linear(dim, dim, bias=False)

    def forward(
        self, x: Tensor, pos: Tensor, neighbor_idx: Tensor, neighbor_mask: Tensor
    ) -> Tensor:
        n = x.shape[1]
        # the lists hold the nucleus itself, which has its own weights
        itself = torch.arange(n, device=x.device)[:, None]
        mask = (neighbor_mask & (neighbor_idx != itself)).unsqueeze(-1).to(x.dtype)
        safe_idx = neighbor_idx.clamp(min=0)
        offsets = (pos[0][safe_idx] - pos[0].unsqueeze(1)) / self.offset_scale
        features, code = self.features(x)[:, safe_idx], self.pos_mlp(offsets)
        if self.paired:
            messages = self.activation(features + code) * mask
        else:
            messages = (self.activation(features) + self.activation(code)) * mask
        mean = messages.sum(dim=2) / mask.sum(dim=1).clamp(min=1)
        return self.own(x) + self.neighbors(mean)
