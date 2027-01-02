from typing import Any

import numpy as np
import pandas as pd
import torch
from einops import rearrange
from numpy.typing import NDArray

from nuclei_graph.data.benign_epithelium import BenignEpitheliumTable
from nuclei_graph.data.context_swap import (
    ContextSwap,
    Piece,
    cut_piece,
    median_neighbour_distance,
    near_piece,
    rotation,
)
from nuclei_graph.data.datasets.crop.base import BaseCropDataset
from nuclei_graph.data.foci import FociTable
from nuclei_graph.data.surroundings import carcinoma_share
from nuclei_graph.nuclei_graph_typing import Sample, Targets


class NucleiClassificationDataset(BaseCropDataset):
    """Crops (training) or whole slides (evaluation) with nucleus labels.

    Args:
        foci: URI or path of the focus table (`nuclei_graph.data.foci`). With it, each sample's
            labels also hold `focus_nuclei`, the size (carcinoma nuclei) of each nucleus's focus
            (0 outside carcinoma), for the focus-size loss weight.
        benign_epithelium: URI or path of the benign-epithelium table
            (`nuclei_graph.data.benign_epithelium`). With it, each sample's labels also hold
            `benign_epithelium`, whether each nucleus is benign epithelium (training only; no
            random draw).
        surroundings_um: A radius. With it, each sample's labels also hold `surroundings`, the
            carcinoma share among the other supervised nuclei of the slide within it
            (`nuclei_graph.data.surroundings`; training only, no random draw).
        context_swap: Pastes pieces of other slides into the crops
            (`nuclei_graph.data.context_swap`; training crops only). With `benign_epithelium`,
            benign pieces are grown from benign-epithelium nuclei, otherwise from any negative
            nucleus. Pasted nuclei keep the labels, focus sizes and flags of their own slide.
            Its `carcinoma_min_focus_nuclei` needs `foci`.
    """

    def __init__(
        self,
        *args: Any,
        foci: str | None = None,
        benign_epithelium: str | None = None,
        surroundings_um: float | None = None,
        context_swap: ContextSwap | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.foci = FociTable(foci) if foci is not None else None
        self.benign_epithelium = (
            BenignEpitheliumTable(benign_epithelium)
            if benign_epithelium is not None
            else None
        )
        self.surroundings_um = surroundings_um
        assert surroundings_um is None or context_swap is None, (
            "the share of the surroundings is that of the slide, not of swapped tissue"
        )
        self.context_swap = None if self.full_slide else context_swap
        if self.context_swap is not None:
            assert self.embedding_mode != "bbox" or self.patches_path is not None, (
                "context_swap with embedding_mode='bbox' needs patches_path"
            )
            swap = self.context_swap
            carcinoma = self.metadata["is_carcinoma"].to_numpy(bool)
            large = np.ones(len(carcinoma), bool)
            if swap.carcinoma_min_focus_nuclei > 0:
                assert self.foci is not None, (
                    "context_swap.carcinoma_min_focus_nuclei needs foci"
                )
                largest = [
                    self.foci.largest_focus(s) for s in self.metadata["slide_id"]
                ]
                large = np.array(largest) >= swap.carcinoma_min_focus_nuclei
            # the slides that can give a piece, by the class of its seed (True: carcinoma)
            self.donors = {
                True: carcinoma & large,
                False: ~carcinoma
                if swap.benign_negative_slides
                else ~np.zeros_like(carcinoma),
            }
        # the slide (metadata row, nuclei) of the previous crop: the first donor of the next
        self.previous: tuple[int, pd.DataFrame] | None = None

    @property
    def nuclei_columns(self) -> list[str]:
        columns = super().nuclei_columns
        if self.context_swap is not None and "polygon" not in columns:
            columns.append("polygon")
        return columns

    def grow_piece(
        self,
        slide_idx: int,
        carcinoma: bool,
        size: int,
        nuclei: pd.DataFrame | None = None,
    ) -> Piece | None:
        """A piece of the slide with `size` nuclei of the class (None if it has no seed).

        With `carcinoma_min_focus_nuclei`, a carcinoma piece has at most the nuclei of the
        focus of its seed.

        `nuclei` are the slide's nuclei if they are already read.
        """
        assert self.context_swap is not None
        swap = self.context_swap
        slide = self.metadata.iloc[slide_idx]
        if nuclei is None:
            nuclei = self.get_nuclei(slide.slide_nuclei_path, self.nuclei_columns)
        ids = nuclei["id"].to_numpy()
        n = len(nuclei)
        focus_nuclei = (
            self.foci.focus_sizes(slide.slide_id, n, ids)
            if self.foci is not None
            else None
        )
        sup = self.get_nuclei_sup(slide.slide_id, ids)
        targets = sup.get_targets(n).numpy()
        sup_mask = sup.get_sup_mask(n).numpy()
        benign = (
            self.benign_epithelium.mask(slide.slide_id, n, ids)
            if self.benign_epithelium is not None
            else None
        )
        if carcinoma:
            is_class = (targets == 1) & sup_mask
        elif benign is not None:
            is_class = benign & (targets == 0) & sup_mask
        else:
            is_class = (targets == 0) & sup_mask
        seeds = np.flatnonzero(is_class)
        if carcinoma and swap.carcinoma_min_focus_nuclei > 0:
            assert focus_nuclei is not None
            seeds = seeds[focus_nuclei[seeds] >= swap.carcinoma_min_focus_nuclei]
        if len(seeds) == 0:
            return None
        seed = int(seeds[np.random.randint(len(seeds))])
        if carcinoma and swap.carcinoma_min_focus_nuclei > 0:
            assert focus_nuclei is not None
            size = min(size, int(focus_nuclei[seed]))  # no larger than its focus

        centroids = self.get_centroids(nuclei, slide.mpp_x, slide.mpp_y)
        grow = min(n, max(swap.grow_min, swap.grow_factor * size))
        index = cut_piece(
            self.get_crop_indices(centroids, [seed], grow), is_class, size
        )
        if len(index) == 0:
            return None

        mpps = np.array([slide.mpp_x, slide.mpp_y], dtype=np.float32)
        centre = centroids[index].mean(axis=0)
        polygons = np.array(nuclei["polygon"].iloc[index].tolist(), dtype=np.float32)
        polygons = rearrange(polygons, "n (v c) -> n v c", c=2) * mpps - centre
        return Piece(
            slide=slide_idx,
            index=index,
            ids=ids,
            pos=(centroids[index] - centre).astype(np.float32),
            polygons=polygons.astype(np.float32),
            labels=targets[index],
            sup_mask=sup_mask[index],
            focus_nuclei=focus_nuclei[index] if focus_nuclei is not None else None,
            benign_epithelium=benign[index] if benign is not None else None,
            carcinoma=carcinoma,
        )

    def draw_piece(self, host_idx: int) -> Piece | None:
        """A piece of a drawn class and size from another slide (None if none was found).

        The slide of the previous crop is tried first, since its nuclei are in memory (in
        training, the previous crop of the same loader worker); if it is the same slide, cannot
        give the class or has no seed of it, slides are drawn.
        """
        assert self.context_swap is not None
        swap = self.context_swap
        carcinoma = bool(np.random.rand() < swap.carcinoma_prob)
        size = swap.draw_size()
        allowed = self.donors[carcinoma]
        previous = self.previous
        if previous is not None and previous[0] != host_idx and allowed[previous[0]]:
            piece = self.grow_piece(previous[0], carcinoma, size, previous[1])
            if piece is not None:
                return piece
        donors = np.flatnonzero(allowed)
        donors = donors[donors != host_idx]
        for _ in range(swap.donor_draws if len(donors) > 0 else 0):
            donor = int(donors[np.random.randint(len(donors))])
            piece = self.grow_piece(donor, carcinoma, size)
            if piece is not None:
                return piece
        return None

    def place_pieces(
        self,
        pieces: list[Piece],
        pos: NDArray[np.float32],
        labels: NDArray[np.float32],
        sup_mask: NDArray[np.bool_],
    ) -> tuple[list[NDArray[np.int64]], list[NDArray[np.float32]]]:
        """Places the pieces on the crop (positions `pos` in µm) one after another.

        Each piece is centred on a nucleus of the crop of a drawn class and removes the nuclei
        (of the crop and of earlier pieces) too close to its own. Returns, for the crop and then
        each piece, the members that remain, and for each piece the rotation and shift (µm)
        that place it.
        """
        assert self.context_swap is not None
        swap = self.context_swap
        margin = swap.clear_factor * median_neighbour_distance(pos)
        xy, alive, moves = [pos], [np.ones(len(pos), bool)], []
        for piece in pieces:
            wanted = float(np.random.rand() < swap.site_carcinoma_prob)
            sites = np.flatnonzero(alive[0] & sup_mask & (labels == wanted))
            if len(sites) == 0:
                sites = np.flatnonzero(alive[0])
            rot = rotation(swap.draw_angle())
            # a crop whose nuclei are all covered keeps the piece on its first nucleus
            site = pos[sites[np.random.randint(len(sites))]] if len(sites) else pos[0]
            piece_xy = piece.pos @ rot.T + site
            for k in range(len(xy)):
                alive[k] &= ~near_piece(piece_xy, xy[k], margin)
            xy.append(piece_xy)
            alive.append(np.ones(len(piece_xy), bool))
            moves.append(np.concatenate([rot, site[None]]).astype(np.float32))
        return [np.flatnonzero(a) for a in alive], moves

    def swap_context(
        self,
        idx: int,
        slide: Any,
        nuclei: Any,
        centroids: NDArray[np.float32],
        crop_indices: NDArray[np.int64],
        labels: Targets,
        sup_mask: torch.Tensor,
    ) -> Sample | None:
        """The crop with pieces of other slides pasted in (None if it receives none)."""
        assert self.context_swap is not None and labels["nuclei"] is not None
        count = self.context_swap.draw_count()
        pieces = [p for _ in range(count) if (p := self.draw_piece(idx)) is not None]
        if not pieces:
            return None

        mpps = np.array([slide.mpp_x, slide.mpp_y], dtype=np.float32)
        pos = centroids[crop_indices].astype(np.float32)
        keep, moves = self.place_pieces(
            pieces, pos, labels["nuclei"].numpy(), sup_mask.numpy()
        )
        host_keep, piece_keep = keep[0], keep[1:]

        polygons = np.array(nuclei["polygon"].iloc[crop_indices].tolist())
        polygons = rearrange(polygons, "n (v c) -> n v c", c=2).astype(np.float32)
        parts, positions = [polygons[host_keep]], [pos[host_keep]]
        for piece, k, move in zip(pieces, piece_keep, moves, strict=True):
            assert piece.polygons.shape[1] == polygons.shape[1], "polygon vertices"
            rot, site = move[:2], move[2]
            parts.append((piece.polygons[k] @ rot.T + site) / mpps)
            positions.append(piece.pos[k] @ rot.T + site)
        crop_polygons = np.concatenate(parts).astype(np.float32)
        crop_pos = np.concatenate(positions).astype(np.float32)

        if self.augmentations is not None:
            crop_polygons = self.augmentations(polygons=crop_polygons)["polygons"]
            crop_pos = crop_polygons.mean(axis=1) * mpps
        crop_pos_centered = (crop_pos - crop_pos.mean(axis=0)).astype(np.float32)

        features, bboxes = None, None
        if self.embedding_mode in ("efd", "efd_own_bbox"):
            features = self.get_efd_features(crop_polygons, slide.mpp_x, slide.mpp_y)
        elif self.embedding_mode == "blank":
            features = np.zeros((len(crop_pos), 1), dtype=np.float32)
        else:
            features = self.get_orientation_features(
                crop_polygons, slide.mpp_x, slide.mpp_y
            )
        if self.embedding_mode in ("bbox", "efd_own_bbox"):
            bboxes = torch.cat(
                [
                    self.read_nuclei_bboxes(
                        slide.slide_id, crop_indices[host_keep], nuclei["id"].to_numpy()
                    ),
                    *(
                        self.read_nuclei_bboxes(
                            self.metadata.iloc[p.slide].slide_id, p.index[k], p.ids
                        )
                        for p, k in zip(pieces, piece_keep, strict=True)
                    ),
                ]
            )

        def joined(host: torch.Tensor, name: str) -> torch.Tensor:
            values = [
                getattr(p, name)[k] for p, k in zip(pieces, piece_keep, strict=True)
            ]
            return torch.cat(
                [host[host_keep], *(torch.from_numpy(v).to(host.dtype) for v in values)]
            )

        swapped = Targets(nuclei=joined(labels["nuclei"], "labels"), graph=None)
        for name in ("focus_nuclei", "benign_epithelium"):
            values = labels.get(name)
            if values is not None:
                swapped[name] = joined(values, name)  # type: ignore[literal-required]

        return Sample(
            {
                "features": torch.as_tensor(features, dtype=torch.float32),
                "bboxes": bboxes,
                "labels": swapped,
                "pos": torch.as_tensor(crop_pos_centered, dtype=torch.float32),
                "sup_mask": joined(sup_mask, "sup_mask"),
                "seq_len": torch.tensor(len(crop_pos), dtype=torch.int32),
                "metadata": None,
            }
        )

    def __getitem__(self, idx: int) -> Sample:
        slide = self.metadata.iloc[idx]
        nuclei = self.get_nuclei(slide.slide_nuclei_path, self.nuclei_columns)
        centroids = self.get_centroids(nuclei, slide.mpp_x, slide.mpp_y)

        crop_indices = np.arange(len(nuclei), dtype=int)
        ids = nuclei["id"].to_numpy()
        nuclei_sup = self.get_nuclei_sup(slide.slide_id, ids)

        # Crop Generation
        if not self.full_slide:
            target_size = self.get_crop_size(len(nuclei))

            if not slide.is_carcinoma:
                crop_indices = self.get_crop_indices(
                    centroids, nuclei_sup.get_neg_seeds(len(nuclei)), target_size
                )
            else:
                # Target nuclei positivity distribution:
                # 50% positive, 25% negative (from pos slides), 25% negative (from neg slides).
                # Assuming sampler yields 75% positive slides, select a positive seed with proba 2/3.
                valid_seeds = (
                    nuclei_sup.get_pos_seeds(len(nuclei))
                    if torch.rand(1).item() < (2.0 / 3.0)
                    else nuclei_sup.get_neg_seeds(len(nuclei))
                )
                crop_indices = self.get_crop_indices(
                    centroids, valid_seeds, target_size
                )
        assert crop_indices is not None

        # Supervision
        crop_indices_t = torch.from_numpy(crop_indices).long()
        crop_nuclei_labels = nuclei_sup.get_targets(len(nuclei))[crop_indices_t]
        labels = Targets(nuclei=crop_nuclei_labels, graph=None)
        if self.foci is not None:
            sizes = self.foci.focus_sizes(slide.slide_id, len(nuclei), ids)
            labels["focus_nuclei"] = torch.from_numpy(sizes)[crop_indices_t]
        if self.benign_epithelium is not None:
            flags = self.benign_epithelium.mask(slide.slide_id, len(nuclei), ids)
            labels["benign_epithelium"] = torch.from_numpy(flags)[crop_indices_t]
        sup_mask = nuclei_sup.get_sup_mask(len(nuclei))[crop_indices_t]
        if self.surroundings_um is not None:
            share = carcinoma_share(
                centroids,
                nuclei_sup.get_targets(len(nuclei)).numpy(),
                nuclei_sup.get_sup_mask(len(nuclei)).numpy(),
                crop_indices,
                self.surroundings_um,
            )
            labels["surroundings"] = torch.from_numpy(share)

        if self.context_swap is not None:
            swapped = self.swap_context(
                idx, slide, nuclei, centroids, crop_indices, labels, sup_mask
            )
            self.previous = (idx, nuclei)
            if swapped is not None:
                return swapped

        # Geometry & Augmentations
        crop_polygons, crop_pos, crop_pos_centered = self.process_geometry(
            nuclei, crop_indices, centroids, slide
        )

        # Embeddings
        crop_geom_features, crop_bboxes = self.generate_embeddings(
            crop_polygons, crop_pos, slide, nuclei, crop_indices
        )

        return Sample(
            {
                "features": torch.as_tensor(crop_geom_features, dtype=torch.float32)
                if crop_geom_features is not None
                else None,
                "bboxes": crop_bboxes,
                "labels": labels,
                "pos": torch.as_tensor(crop_pos_centered, dtype=torch.float32),
                "sup_mask": sup_mask,
                "seq_len": torch.tensor(len(crop_indices), dtype=torch.int32),
                "metadata": None,
            }
        )
