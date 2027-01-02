import torch
from timm.layers.drop import DropPath
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint

from nuclei_graph.configuration import Config
from nuclei_graph.modeling.layers import GeGLU, RotarySparseAttention
from nuclei_graph.modeling.layers.attention import (
    NeighborMean,
    NeighborMessages,
    RelativePositionValueAttention,
)
from nuclei_graph.modeling.layers.surroundings import CalledSurroundings
from nuclei_graph.nuclei_graph_typing import (
    CONTEXT_MODES,
    EMBEDDING_MODES,
    Outputs,
)


class CNN(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(32, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))


# variants that read the neighbor lists
EXACT_NEIGHBORS = ("rel_value", "sage", "mpnn", "mpnn_apart")


class Layer(nn.Module):
    def __init__(self, config: Config, drop_path_rate: float = 0.0) -> None:
        super().__init__()
        attention_variant = config.get("attention_variant", "standard")
        context = config.get("context", "knn")
        use_rope = config.get("use_rope", True)
        offset_scale = config.get("offset_scale", 1.0)
        assert context in CONTEXT_MODES, f"Invalid context: {context}"
        assert context != "none" or attention_variant == "standard", (
            f"context='none' requires attention_variant='standard', got '{attention_variant}'"
        )

        if attention_variant == "standard":
            self.self_attn = RotarySparseAttention(
                dim=config.dim,
                num_heads=config.num_heads,
                context=context,
                use_rope=use_rope,
            )
        elif attention_variant == "vrope":
            self.self_attn = RotarySparseAttention(
                dim=config.dim,
                num_heads=config.num_heads,
                rotate_v=True,
                context=context,
                use_rope=use_rope,
            )
        elif attention_variant == "rel_value":
            self.self_attn = RelativePositionValueAttention(
                dim=config.dim, num_heads=config.num_heads, offset_scale=offset_scale
            )
        elif attention_variant == "sage":
            self.self_attn = NeighborMean(dim=config.dim, offset_scale=offset_scale)
        elif attention_variant in ("mpnn", "mpnn_apart"):
            self.self_attn = NeighborMessages(
                dim=config.dim,
                offset_scale=offset_scale,
                paired=attention_variant == "mpnn",
            )
        else:
            raise ValueError(f"Unknown attention_variant: {attention_variant}")

        self.attention_variant = attention_variant
        self.ffn = GeGLU(dim=config.dim, hidden_dim=config.hidden_dim)
        self.pre_attn_norm = nn.RMSNorm(config.dim)
        self.pre_ffn_norm = nn.RMSNorm(config.dim)
        self.drop_path = (
            DropPath(drop_prob=drop_path_rate)
            if drop_path_rate > 0.0
            else nn.Identity()
        )

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        block_mask: BlockMask | None,
        neighbor_idx: Tensor | None,
        neighbor_mask: Tensor | None,
    ) -> Tensor:
        y = self.pre_attn_norm(x)
        if self.attention_variant in EXACT_NEIGHBORS:
            attn_out = self.self_attn(y, pos, neighbor_idx, neighbor_mask)
        else:
            attn_out = self.self_attn(y, pos, block_mask)
        x = x + self.drop_path(attn_out)

        y = self.pre_ffn_norm(x)
        x = x + self.drop_path(self.ffn(y))
        return x


class Transformer(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.embedding_mode = config.get("embedding_mode", "efd")
        assert self.embedding_mode in EMBEDDING_MODES, (
            f"Invalid embedding_mode: {self.embedding_mode}"
        )

        dpr = [
            x.item()
            for x in torch.linspace(0, config.drop_path_rate, config.num_layers)
        ]
        self.layers = nn.ModuleList(
            Layer(config, drop_path_rate=dpr[i]) for i in range(config.num_layers)
        )

        # Projections based on the selected embedding mode
        if self.embedding_mode in ("efd", "efd_own_bbox"):
            self.batch_norm = nn.BatchNorm1d(config.norm_dim)
            self.input_proj = nn.Linear(config.node_features, config.dim)
        elif self.embedding_mode == "blank":
            self.blank_token = nn.Parameter(torch.empty(config.dim))
            nn.init.normal_(self.blank_token, std=0.02)
        if self.embedding_mode in ("bbox", "efd_own_bbox"):
            self.patch_content = config.get("patch_content", "stain")
            assert self.patch_content in ("stain", "mask"), self.patch_content
            self.patch_cnn = CNN(out_dim=config.dim)
            # in place, so the state dict keys (and checkpoints) are unchanged
            self.patch_cnn.compile()
        if self.embedding_mode == "bbox":
            self.angle_proj = nn.Linear(2, config.dim)  # (cos 2ψ, sin 2ψ)
        elif self.embedding_mode == "efd_own_bbox":
            # joins each nucleus's own patch after the context layers: the tokens that the
            # neighbors read hold outlines only
            self.own_norm = nn.RMSNorm(config.dim)
            self.own_ffn = GeGLU(dim=config.dim, hidden_dim=config.hidden_dim)

        self.final_norm = nn.RMSNorm(config.dim)
        self.class_head = nn.Linear(config.dim, config.num_classes)

        # the last step: what is called around each nucleus is added to its own logit
        surroundings = config.get("called_surroundings")
        self.called_surroundings = (
            CalledSurroundings(**surroundings) if surroundings is not None else None
        )

        self.attn_head = nn.Sequential(
            nn.Linear(config.dim, config.dim // 2),
            nn.Tanh(),
            nn.Linear(config.dim // 2, 1),
        )

    def embed_efd(self, x: Tensor, real_seq_len: int) -> Tensor:
        norm_dim = self.batch_norm.num_features
        not_to_norm = x[..., norm_dim:]  # angles

        norm_full = torch.zeros_like(x[..., :norm_dim])
        norm_full[:real_seq_len] = self.batch_norm(x[:real_seq_len, :norm_dim])

        return torch.cat([norm_full, not_to_norm], dim=-1)

    def embed_patches(self, bboxes: Tensor, chunk_size: int = 1024) -> Tensor:
        """Embeds nuclei image patches via CNN.

        With `patch_content: mask` only the silhouette is left of the stained patch: the
        nucleus black on the white that the patches have around it.
        """
        outputs = []

        # process in chunks to avoid memory issues with large batches
        for i in range(0, bboxes.size(0), chunk_size):
            chunk = bboxes[i : i + chunk_size].float()
            if self.patch_content == "mask":
                white = (chunk == 255).all(dim=1, keepdim=True)
                chunk = (white * 255.0).expand_as(chunk)
            chunk = (chunk / 127.5) - 1.0
            outputs.append(self.patch_cnn(chunk))
        return torch.cat(outputs, dim=0)

    def prepare_features(
        self,
        x: Tensor,
        pos: Tensor,
        bboxes: Tensor | None,
        real_seq_len: int,
        seq_lens: Tensor,
    ) -> Tensor:
        if self.embedding_mode in ("efd", "efd_own_bbox"):
            assert x is not None, "Features cannot be None in the 'efd' modes."
            feats = self.embed_efd(x, real_seq_len)
            return self.input_proj(feats)
        elif self.embedding_mode == "blank":
            total_len = pos.shape[0]
            feats = self.blank_token.new_zeros(total_len, self.blank_token.shape[0])
            feats[:real_seq_len] = self.blank_token
            return feats

        assert bboxes is not None, "Bounding boxes cannot be None in 'bbox' mode."
        assert x is not None, "Orientations cannot be None in 'bbox' mode."
        # patches are orientation-normalized, so the orientation is added back;
        # padding stays zero (as in 'blank' mode) instead of going through the CNN
        real = self.embed_patches(bboxes[:real_seq_len]) + self.angle_proj(
            x[:real_seq_len]
        )
        feats = real.new_zeros(pos.shape[0], real.shape[-1])
        feats[:real_seq_len] = real
        return feats

    def add_own_patches(
        self, x: Tensor, bboxes: Tensor | None, real_seq_len: int
    ) -> Tensor:
        """Adds each nucleus's patch to its own output of the context layers (1, tokens, dim).

        The block works on every nucleus alone, so no nucleus sees the patch of another one.
        """
        assert bboxes is not None, "Bounding boxes cannot be None with own patches."
        real = x[:, :real_seq_len] + self.embed_patches(bboxes[:real_seq_len])
        real = real + self.own_ffn(self.own_norm(real))
        return torch.cat([real, x[:, real_seq_len:]], dim=1)

    def pool(
        self, x: Tensor, attn_scores: Tensor, seq_lens_list: list[int]
    ) -> tuple[Tensor, Tensor]:
        """Pools node features/logits into graph features using attention scores as weights."""
        x_split = torch.split(x, seq_lens_list)
        attn_scores_split = torch.split(attn_scores, seq_lens_list)

        pooled_list = []
        attn_weights_list = []

        for score, _x in zip(attn_scores_split, x_split, strict=True):
            weights = torch.nan_to_num(torch.softmax(score, dim=0), nan=0.0)
            pooled_list.append(torch.sum(weights * _x, dim=0))
            attn_weights_list.append(weights)

        return torch.stack(pooled_list), torch.cat(attn_weights_list)

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        block_mask: BlockMask | None,
        seq_lens: Tensor,
        neighbor_idx: Tensor | None = None,
        bboxes: Tensor | None = None,
    ) -> Outputs:
        real_seq_len = int(seq_lens.sum().item())
        x = self.prepare_features(x, pos, bboxes, real_seq_len, seq_lens)

        x = x.unsqueeze(0)
        pos = pos.unsqueeze(0)

        neighbor_mask = neighbor_idx >= 0 if neighbor_idx is not None else None

        for layer in self.layers:
            x = checkpoint(
                layer,
                x,
                pos,
                block_mask,
                neighbor_idx,
                neighbor_mask,
                use_reentrant=False,
            )
        if self.embedding_mode == "efd_own_bbox":
            x = self.add_own_patches(x, bboxes, real_seq_len)
        x = self.final_norm(x)
        x = x.squeeze(0)

        nuclei_logits = self.class_head(x)[:real_seq_len]
        x = x[:real_seq_len]

        seq_lens_list = seq_lens.tolist()
        local = {}
        if self.called_surroundings is not None:
            local["local"] = nuclei_logits
            nuclei_logits = self.called_surroundings(
                nuclei_logits, pos[0, :real_seq_len], seq_lens_list
            )
        attn_scores = self.attn_head(x)
        graph_logits, attn_weights = self.pool(
            nuclei_logits, attn_scores, seq_lens_list
        )

        return Outputs(
            graph=graph_logits,
            nuclei=nuclei_logits[:real_seq_len],
            attn_weights=attn_weights,
            **local,
        )
