"""Renderer-based pixel-exact layout & text-collision auditor for NMI figures."""
from __future__ import annotations

from matplotlib.text import Text


def audit_figure(fig, name: str, pad_px: float = 0.0):
    """Draw figure on Agg canvas and audit all genuinely visible Text bounding boxes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox  # pixels

    items = []
    for ax in fig.axes:
        candidates = []
        candidates.extend(ax.texts)
        if ax.title.get_visible() and (ax.title.get_text() or '').strip():
            candidates.append(ax.title)
        if ax.axison:
            if ax.xaxis.get_visible():
                candidates.append(ax.xaxis.label)
                for tick in ax.xaxis.get_major_ticks():
                    if tick.label1.get_visible():
                        candidates.append(tick.label1)
                    if tick.label2.get_visible():
                        candidates.append(tick.label2)
            if ax.yaxis.get_visible():
                candidates.append(ax.yaxis.label)
                for tick in ax.yaxis.get_major_ticks():
                    if tick.label1.get_visible():
                        candidates.append(tick.label1)
                    if tick.label2.get_visible():
                        candidates.append(tick.label2)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            candidates.extend(leg.get_texts())

        seen_ids = set()
        for t in candidates:
            if not isinstance(t, Text) or id(t) in seen_ids:
                continue
            seen_ids.add(id(t))
            if not t.get_visible():
                continue
            s = (t.get_text() or '').strip()
            if not s:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0.5 or bb.height <= 0.5:
                continue
            items.append((s.replace('\n', ' / '), bb, ax))

    clipped = []
    overlaps = []
    for s, bb, _ in items:
        if (
            bb.x0 < fig_bbox.x0 - 0.5
            or bb.x1 > fig_bbox.x1 + 0.5
            or bb.y0 < fig_bbox.y0 - 0.5
            or bb.y1 > fig_bbox.y1 + 0.5
        ):
            clipped.append((s, (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1))))

    for i in range(len(items)):
        s1, b1, _ = items[i]
        for j in range(i + 1, len(items)):
            s2, b2, _ = items[j]
            ix0 = max(b1.x0, b2.x0) + pad_px
            iy0 = max(b1.y0, b2.y0) + pad_px
            ix1 = min(b1.x1, b2.x1) - pad_px
            iy1 = min(b1.y1, b2.y1) - pad_px
            if ix1 > ix0 and iy1 > iy0:
                area = (ix1 - ix0) * (iy1 - iy0)
                min_area = min(b1.width * b1.height, b2.width * b2.height)
                if area > 2.0 and (area / max(min_area, 1.0)) > 0.01:
                    overlaps.append((s1, s2, round(area, 1), round(100.0 * area / max(min_area, 1.0), 1)))

    return dict(name=name, total_texts=len(items), clipped=clipped, overlaps=overlaps)
