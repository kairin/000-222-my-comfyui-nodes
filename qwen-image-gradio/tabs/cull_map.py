"""Photo culling: the Map sub-tab (a 2D projection of the DINOv3 vectors, and a burst's similarity heatmap). Not a tab.

Projection: UMAP (umap-learn, cosine metric) when it is installed, else t-SNE (scikit-learn, cosine), PCA for 3 or 4
photos. It is computed once per scan and kept; regrouping only re-colours it. Plotly figures for gr.Plot.

Colour follows the design: the 8 largest bursts get plotly's default categorical hues in a fixed order (by size, then
group number); every other photo is one muted "other" trace (ui_style's paper ramp); keepers are stars, not a colour.
The heatmap is one hue, light to dark (the safelight ramp).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import ui_style as ui

MAX_HUES = 8


def project(vectors: np.ndarray) -> tuple[np.ndarray, str]:
    """2D coordinates for the vectors and the method's name."""
    n = len(vectors)
    if n < 3:
        return np.column_stack([np.arange(n, dtype=np.float32), np.zeros(n, dtype=np.float32)]), "a line"
    if n < 5:
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(vectors).astype(np.float32), "PCA"
    try:
        import umap   # optional: umap-learn (pulls numba; its first import compiles for ~20 s)
        xy = umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.1, metric="cosine", random_state=42,
                       n_jobs=1).fit_transform(vectors)
        return np.asarray(xy, dtype=np.float32), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=float(min(30, max(2, (n - 1) // 3))),
                  random_state=42).fit_transform(vectors)
        return np.asarray(xy, dtype=np.float32), "t-SNE"


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=48, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), hovermode="closest")
    return fig


def scatter(scored: pd.DataFrame, xy: np.ndarray, method: str) -> go.Figure:
    """The photos in the 2D projection: the 8 largest bursts coloured, the rest muted; keepers are stars."""
    df = scored.assign(x=xy[:, 0], y=xy[:, 1])
    sizes = df.groupby("group_id").size()
    bursts = sorted((g for g, s in sizes.items() if s > 1), key=lambda g: (-sizes[g], g))[:MAX_HUES]
    fig = go.Figure()
    hover = "%{customdata[0]}<br>group %{customdata[1]} · %{customdata[2]}<br>score %{customdata[3]:.1f} / 10<extra></extra>"

    def add(part: pd.DataFrame, name: str, color=None):
        custom = np.column_stack([part["name"], part["group_id"], np.where(part["is_winner"], "keeper", "rejected"),
                                  part["score"].astype(float) * 10])
        marker = dict(size=np.where(part["is_winner"], 16, 9), symbol=np.where(part["is_winner"], "star", "circle"),
                      line=dict(width=1, color=ui.PAPER.c50))
        if color is not None:
            marker["color"] = color
        fig.add_trace(go.Scatter(x=part["x"], y=part["y"], mode="markers", name=name, marker=marker,
                                 customdata=custom, hovertemplate=hover))

    for g in bursts:
        add(df[df["group_id"] == g], f"burst {g} ({sizes[g]})")
    rest = df[~df["group_id"].isin(bursts)]
    if len(rest):
        add(rest, "other groups and singles", ui.PAPER.c400)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title=None)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title=None)
    return _layout(fig, f"DINOv3 vectors ({method}) · {sizes.size} groups · stars are keepers", 560)


def heatmap(scored: pd.DataFrame, vectors: np.ndarray, gid: int) -> go.Figure:
    """Cosine similarity between the photos of one group (how tight a burst is)."""
    pos = np.flatnonzero(scored["group_id"].to_numpy() == int(gid))
    if not len(pos):
        return _layout(go.Figure(), "No such group", 300)
    labels = [f"{'★ ' if w else ''}{n}" for n, w in zip(scored["name"].iloc[pos], scored["is_winner"].iloc[pos],
                                                       strict=True)]
    sim = np.clip(vectors[pos] @ vectors[pos].T, -1, 1)
    scale = [[0.0, ui.SAFELIGHT.c50], [0.5, ui.SAFELIGHT.c300], [1.0, ui.SAFELIGHT.c800]]
    fig = go.Figure(go.Heatmap(z=sim, x=labels, y=labels, zmin=float(min(0.5, sim.min())), zmax=1.0,
                               colorscale=scale, colorbar=dict(title="cosine"),
                               hovertemplate="%{y}<br>%{x}<br>similarity %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, f"Group {gid}: cosine similarity inside the group ({len(pos)} shots)",
                   max(320, min(720, 120 + 28 * len(pos))))


def stats_line(scored: pd.DataFrame) -> str:
    sizes = scored.groupby("group_id").size()
    return (f"{len(scored)} photos · {len(sizes)} groups · largest {int(sizes.max())} · singles "
            f"{int((sizes == 1).sum())} · kept {int(scored['is_winner'].sum())}")
