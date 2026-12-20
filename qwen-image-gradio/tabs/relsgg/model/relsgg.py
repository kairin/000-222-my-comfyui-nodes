"""RelSGG: the relation head.

    Backbone                 dense patch features F of the image
    SoftSpatialPool          one feature per box (and per union / contact zone)
    RelatednessPairSampler   K ordered pairs worth scoring
    RelGeomEncoder           geometry of each pair
    pair_proj                fused pair representation
    RelationTransformer      pairs attend to each other and to the scene
    DeformableRelRead        pairs read the scene at learned points
    RelationInteractionBlock refinement with the scene
    VocabHead                cosine against the predicate vocabulary

Inputs are an image and boxes (masks optional). Object class labels are
never an input.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import RelSGGConfig
from ..scoring import ScoreContract
from .backbone import Backbone, RelationInteractionBlock
from .deformable import DeformableRelRead
from .geometry import BoxPromptEncoder, RelGeomEncoder
from .pooling import SoftSpatialPool, union_box
from .sampler import RelatednessPairSampler
from .transformer import RelationTransformer
from .vocab_head import VocabHead


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], -1).clamp(0, 1)


class RelSGG(nn.Module):
    def __init__(self, config: Optional[RelSGGConfig] = None):
        super().__init__()
        config = config if config is not None else RelSGGConfig()
        self.config = config
        c = config

        self.backbone = Backbone(model_name=c.backbone_model, patch_size=c.patch_size,
                                 pretrained=c.backbone_pretrained)
        backbone_dim = self.backbone.d_model

        self.box_prompt_encoder = BoxPromptEncoder(
            d_model=c.d_model, num_freqs=c.pe_num_freqs, max_octave=c.pe_max_octave)
        self.geo_encoder = RelGeomEncoder(d_model=c.d_model)
        self.spatial_pool = SoftSpatialPool(
            d_model=backbone_dim, num_freqs=c.pe_num_freqs, max_octave=c.pe_max_octave)
        self.sampler = RelatednessPairSampler(
            geo_budget=c.geo_budget, final_budget=c.final_budget, feat_dim=backbone_dim,
            neg_weight=c.rel_neg_weight)

        # [v_sub; v_obj; v_union; v_contact; geo] -> d_model. The contact
        # zone is the intersection of the two boxes, or the gap between them
        # when they do not overlap.
        pair_in = backbone_dim * 4 + c.d_model
        self.pair_proj = nn.Linear(pair_in, c.d_model)
        nn.init.xavier_uniform_(self.pair_proj.weight)
        nn.init.zeros_(self.pair_proj.bias)

        self.rel_transformer = RelationTransformer(
            d_model=c.d_model, backbone_dim=backbone_dim, n_self=c.n_self_layers,
            n_cross=c.n_cross_layers, n_heads=c.n_heads, ffn_ratio=c.ffn_ratio,
            dropout=c.dropout)
        self.deformable_read = DeformableRelRead(
            d_model=c.d_model, n_points=c.deformable_points, heads=c.deformable_heads,
            null_slots=c.deformable_nulls)
        self.rel_interaction = RelationInteractionBlock(
            d_model=c.d_model, scene_dim=backbone_dim, n_dep=c.n_dep_layers,
            n_gnd=c.n_gnd_layers, n_heads=c.n_heads, ffn_ratio=c.ffn_ratio, dropout=c.dropout)

        self.vocab_head = VocabHead(d_model=c.d_model, text_dim=c.text_dim,
                                    logit_scale_init=c.logit_scale_init,
                                    proj_layers=c.proj_layers)

        # Semantic query: pair context plus the subject and object features
        # projected into text space, gated (gates start small so training
        # begins from the pure pair-context query).
        self.sub_text_proj = nn.Linear(backbone_dim, c.text_dim, bias=False)
        self.obj_text_proj = nn.Linear(backbone_dim, c.text_dim, bias=False)
        nn.init.xavier_uniform_(self.sub_text_proj.weight)
        nn.init.xavier_uniform_(self.obj_text_proj.weight)
        self.compose_norm = nn.LayerNorm(c.text_dim)
        self.compose_gate = nn.Parameter(torch.tensor([0.1, 0.1]))
        # Category-name embeddings for the training-time object alignment.
        self.register_buffer("W_obj", torch.empty(0))

        # Spatial query: pair context and geometry through their own MLP, so
        # direction (above / below) does not compete with semantics for one
        # projection.
        hidden = max(c.d_model * 2, c.text_dim // 2)
        self.spa_proj = nn.Sequential(
            nn.Linear(c.d_model * 2, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, c.text_dim, bias=False))
        for m in self.spa_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # How predicate and pair-existence logits become one score. Fitted
        # after training (calibration.json), not part of the state dict.
        self.score_contract = ScoreContract()
        # Set by the trainer: [n_sources, V] bool, which vocabulary columns an
        # anchor from each source may be contrasted against.
        self.source_col_allow: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # vocabulary
    # ------------------------------------------------------------------

    def reparameterize(self) -> None:
        self.vocab_head.reparameterize()

    def set_score_contract(self, contract: ScoreContract) -> None:
        self.score_contract = contract

    # ------------------------------------------------------------------
    # forward (inference only)
    # ------------------------------------------------------------------

    def forward(self, images: torch.Tensor, boxes: torch.Tensor,
                box_counts: Optional[torch.Tensor] = None,
                targets: Optional[List[dict]] = None,
                cov: Optional[torch.Tensor] = None,
                fill: Optional[torch.Tensor] = None,
                precomputed_features: Optional[torch.Tensor] = None) -> Dict:
        """
        Args:
            images:     ``[B, 3, H, W]`` float in [0, 1] (normalised here).
            boxes:      ``[B, N, 4]`` normalised cxcywh, zero-padded.
            box_counts: ``[B]`` valid boxes per image (default: all N).
            targets:    must be None: this copy has no training objective.
            cov:        ``[B, N, g, g]`` region coverage rasters from masks
                        (uint8 or float in [0, 1]); a box is its rectangle.
            fill:       ``[B, N]`` region area over box area.
            precomputed_features: fused backbone map to skip the backbone.
        Returns:
            ``logits [B, K, V]``, ``pair_logits [B, K]``, ``sub_idx``,
            ``obj_idx``, ``valid_mask``, ``pred_labels`` (all ``[B, K]``),
            ``pair_features [B, K, d_model]``.
        """
        if targets is not None:
            raise NotImplementedError("this copy of relsgg is inference only: the training code is not vendored")
        B = boxes.shape[0]

        r_iou = r_contact = None
        if cov is not None:
            if cov.dtype == torch.uint8:
                cov = cov.float() / 255.0
            cov = cov.to(boxes.device, dtype=boxes.dtype)
            cov_flat = cov.flatten(2)
            area = cov_flat.sum(-1)
            inter = torch.einsum("bnc,bmc->bnm", cov_flat, cov_flat)
            a_s, a_o = area.unsqueeze(2), area.unsqueeze(1)
            r_iou = inter / (a_s + a_o - inter).clamp(min=1e-6)
            r_contact = inter / torch.minimum(a_s, a_o).clamp(min=1e-6)
            if fill is not None:
                fill = fill.to(boxes.device, dtype=boxes.dtype)

        # 1. scene features
        if precomputed_features is not None:
            F_map = precomputed_features
        else:
            F_map = self.backbone.extract(self.backbone.preprocess(images))   # [B,h,w,d]
        h_f, w_f = F_map.shape[1], F_map.shape[2]
        cov_grid = None
        if cov is not None:
            cov_grid = F.adaptive_avg_pool2d(
                cov.reshape(B * cov.shape[1], 1, cov.shape[2], cov.shape[3]),
                (h_f, w_f)).reshape(B, cov.shape[1], h_f * w_f)

        # 2. per-box features
        v_obj = self.spatial_pool(F_map, boxes, cov=cov_grid)

        # 3. pairs
        (sub_idx, obj_idx, valid_mask, pred_labels,
         _geo_loss, _rel_loss, rel_logits) = self.sampler(
            boxes=boxes, obj_feats=v_obj, box_counts=box_counts, targets=None,
            entity_labels=None)
        K = sub_idx.shape[1]
        B_idx = torch.arange(B, device=boxes.device).unsqueeze(1).expand(B, K)

        # 4. pair features
        sub_boxes_k = boxes[B_idx, sub_idx]
        obj_boxes_k = boxes[B_idx, obj_idx]
        v_sub = v_obj[B_idx, sub_idx]
        v_obj_k = v_obj[B_idx, obj_idx]
        union_boxes_k = union_box(sub_boxes_k, obj_boxes_k)

        union_cov = region_k = None
        if cov_grid is not None:
            union_cov = torch.maximum(cov_grid[B_idx, sub_idx], cov_grid[B_idx, obj_idx])
            f = fill if fill is not None else torch.ones_like(boxes[..., 0])
            region_k = (f[B_idx, sub_idx], f[B_idx, obj_idx],
                        r_iou[B_idx, sub_idx, obj_idx], r_contact[B_idx, sub_idx, obj_idx])
        geo_feat = self.geo_encoder(sub_boxes_k, obj_boxes_k, region_k)          # [B,K,d]

        pair_xyxy = _cxcywh_to_xyxy(torch.stack([sub_boxes_k, obj_boxes_k], 0))
        sub_xyxy, obj_xyxy = pair_xyxy[0], pair_xyxy[1]
        box_tokens = self.box_prompt_encoder.encode_pairs(sub_xyxy, obj_xyxy)   # [B,K,4,d]

        # Contact zone: the intersection when the boxes overlap, the gap
        # between their facing edges when they do not.
        inner_x1 = torch.maximum(sub_xyxy[..., 0], obj_xyxy[..., 0])
        inner_y1 = torch.maximum(sub_xyxy[..., 1], obj_xyxy[..., 1])
        inner_x2 = torch.minimum(sub_xyxy[..., 2], obj_xyxy[..., 2])
        inner_y2 = torch.minimum(sub_xyxy[..., 3], obj_xyxy[..., 3])
        contact_boxes_k = torch.stack(
            [(inner_x1 + inner_x2) * 0.5, (inner_y1 + inner_y2) * 0.5,
             (inner_x2 - inner_x1).abs(), (inner_y2 - inner_y1).abs()], -1)
        # Union and contact zones are pooled in one call (same keys).
        pool_boxes = torch.cat([union_boxes_k, contact_boxes_k], dim=1)
        pool_cov = None
        if union_cov is not None:
            # The contact half keeps a flat raster: log(1) = 0, no bias.
            pool_cov = torch.cat([union_cov, union_cov.new_full(union_cov.shape, 1.0 - 1e-4)], dim=1)
        v_pool = self.spatial_pool(F_map, pool_boxes, cov=pool_cov)
        v_union, v_contact = v_pool[:, :K], v_pool[:, K:]

        pair_input = torch.cat([v_sub, v_obj_k, v_union, v_contact, geo_feat], dim=-1)
        pair_feat = self.pair_proj(pair_input)

        # 5. context: relation transformer, deformable read, interaction block
        padding_mask = ~valid_mask
        r = self.rel_transformer(pair_feat, F_map, box_tokens=box_tokens,
                                 pair_padding_mask=padding_mask, box_token_drop=None)
        scene_d = self.rel_transformer.scene_proj(F_map).permute(0, 3, 1, 2).contiguous()
        anchors = torch.stack([sub_boxes_k, obj_boxes_k, union_boxes_k, contact_boxes_k], dim=2)
        r = self.deformable_read(r, scene_d, anchors)
        scene_flat = F_map.reshape(B, h_f * w_f, F_map.shape[3])
        r = self.rel_interaction(r, scene_flat, query_padding_mask=padding_mask,
                                 grid_hw=(h_f, w_f))

        # 6. queries and scores
        g = self.compose_gate
        q = self.compose_norm(self.vocab_head.proj(r)
                              + g[0] * self.sub_text_proj(v_sub)
                              + g[1] * self.obj_text_proj(v_obj_k))          # [B,K,text_dim]
        q_spa = self.spa_proj(torch.cat([r, geo_feat], dim=-1))
        logits = self.vocab_head.score_query_dual(q, q_spa)                    # [B,K,V]

        return {"logits": logits, "pair_logits": rel_logits, "sub_idx": sub_idx,
                "obj_idx": obj_idx, "valid_mask": valid_mask, "pred_labels": pred_labels,
                "pair_features": r}

    # ------------------------------------------------------------------
    # inference helper
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def predict(self, images: torch.Tensor, boxes: torch.Tensor,
                box_counts: Optional[torch.Tensor] = None, threshold: float = 0.3,
                topk_per_pair: int = 1, **region_kwargs) -> List[List[dict]]:
        """Triplets per image as dicts with ``subject``, ``object``,
        ``predicate``, ``predicate_id`` and ``score`` (the score contract
        applied to the fused logits)."""
        out = self.forward(images, boxes, box_counts=box_counts, targets=None, **region_kwargs)
        logits, pair_logits = out["logits"], out["pair_logits"]
        sub_idx, obj_idx, valid_mask = out["sub_idx"], out["obj_idx"], out["valid_mask"]
        pred_names = self.vocab_head.pred_names
        results: List[List[dict]] = []
        for b in range(images.shape[0]):
            valid_k = valid_mask[b]
            scores = self.score_contract.scores(logits[b, valid_k].float(),
                                                pair_logits[b, valid_k].float())
            sub_b, obj_b = sub_idx[b, valid_k], obj_idx[b, valid_k]
            kk = min(topk_per_pair, scores.shape[-1])
            top_scores, top_preds = scores.topk(kk, dim=-1)
            keep = top_scores >= threshold
            pair_of_hit = keep.nonzero(as_tuple=True)[0]
            sc, order = top_scores[keep].sort(descending=True, stable=True)
            sc_l = sc.tolist()
            pred_l = top_preds[keep][order].tolist()
            sub_l = sub_b[pair_of_hit[order]].tolist()
            obj_l = obj_b[pair_of_hit[order]].tolist()
            results.append([
                {"subject": s, "object": o,
                 "predicate": pred_names[p] if pred_names else str(p),
                 "predicate_id": p, "score": sc_l[i]}
                for i, (s, o, p) in enumerate(zip(sub_l, obj_l, pred_l, strict=True))])
        return results
