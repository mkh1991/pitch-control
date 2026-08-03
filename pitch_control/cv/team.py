"""Team assignment: crop -> frozen SigLIP embedding -> KMeans(k=2) -> home/away.

See the "How team identification works" walkthrough in the milestone-1 plan:

1. Crop each tracked box's torso region (upper half -- avoids grass/shorts,
   centres on the jersey).
2. Embed with a frozen, pretrained SigLIP vision encoder (no fine-tuning
   needed) -- captures pattern/texture/logo, more robust to shadow/lighting
   than an HSV colour histogram.
3. Mean-pool a track's embeddings across its lifetime into one vector.
4. ``KMeans(k=2)`` once across all tracks in the clip -- never per-frame,
   which would flicker.
5. Cluster -> "home"/"away" is a one-time manual label (not inferred).
6. Goalkeeper flag: per-team, the track furthest from the pitch centre in
   metres (mirrors ``metrica_match._find_goalkeeper``'s heuristic, generalised
   to a mean over many frames instead of trusting frame 0 alone) -- this step
   needs pitch-metre positions, i.e. homography must already be applied.

Referees are excluded upstream (they're their own detector class, per
``cv/detect.py``), so nothing here needs to identify them.
"""

from typing import Dict, List, Set

import numpy as np


def torso_crop(image: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Upper half of a box -- avoids grass/shorts, centres on the jersey."""
    x1, y1, x2, y2 = xyxy
    mid_y = y1 + (y2 - y1) * 0.5
    return image[int(y1) : int(mid_y), int(x1) : int(x2)]


class TeamEmbedder:
    """Frozen SigLIP encoder for jersey-crop embeddings."""

    def __init__(
        self, model_name: str = "google/siglip-base-patch16-224", device: str = "cpu"
    ):
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device

    def embed(self, crops: List[np.ndarray]) -> np.ndarray:
        import torch
        from PIL import Image

        images = [Image.fromarray(c) for c in crops if c.size]
        if not images:
            return np.zeros((0, self.model.config.projection_dim))
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.get_image_features(**inputs)
        # get_image_features() returns a BaseModelOutputWithPooling in this
        # transformers version, not a raw tensor -- pooler_output is the
        # per-image embedding.
        result: np.ndarray = output.pooler_output.cpu().numpy()
        return result


def assign_teams(
    track_embeddings: Dict[int, np.ndarray], seed: int = 0
) -> Dict[int, int]:
    """``KMeans(k=2)`` once across all track mean-embeddings -> ``{track_id: 0|1}``.

    The 0/1 cluster labels are arbitrary (KMeans doesn't know "home" from
    "away") -- mapping a cluster to a semantic team name is a one-time manual
    step outside this function, not something to infer here.
    """
    from sklearn.cluster import KMeans  # type: ignore[import-untyped]

    ids = list(track_embeddings)
    if len(ids) < 2:
        return {tid: 0 for tid in ids}
    x = np.stack([track_embeddings[tid] for tid in ids])
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(x)
    return dict(zip(ids, (int(label) for label in labels)))


def flag_goalkeepers(
    mean_pitch_x_by_track: Dict[int, float], team_id_by_track: Dict[int, int]
) -> Set[int]:
    """Per team, the track furthest (in metres) from the pitch centre.

    ``mean_pitch_x_by_track`` should be each track's mean x position in pitch
    metres (centre-origin) across its lifetime -- computed only after
    homography has been applied, not in pixel space.
    """
    goalkeepers: Set[int] = set()
    for team in set(team_id_by_track.values()):
        members = [tid for tid, t in team_id_by_track.items() if t == team]
        if not members:
            continue
        gk = max(members, key=lambda tid: abs(mean_pitch_x_by_track[tid]))
        goalkeepers.add(gk)
    return goalkeepers
