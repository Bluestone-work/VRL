"""Generate the 6 Nature Machine Intelligence figures (v6) following VRL_NMI_图片布置.pptx.

Outputs per figure: PDF (vector, fonttype 42), SVG (editable text), 600-dpi PNG,
publication English caption, and CSV source data, plus layout collision audit report.

Usage:
    python -m scripts.make_nmi_figures_v6 --out /home/wj/桌面/VRL_NMI_figures_v6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nmi_v6 import audit as layout_audit
from scripts.nmi_v6 import style
from scripts.nmi_v6.fig1_fig2 import build_fig1, build_fig2
from scripts.nmi_v6.fig3_fig4 import build_fig3, build_fig4
from scripts.nmi_v6.fig5_fig6 import build_fig5, build_fig6


BUILDERS = {
    'fig1': build_fig1,
    'fig2': build_fig2,
    'fig3': build_fig3,
    'fig4': build_fig4,
    'fig5': build_fig5,
    'fig6': build_fig6,
}


def _write_gallery(out: Path, names: list[str], audit_results: dict):
    cards = []
    for n in names:
        cap = (out / f'{n}_caption.txt').read_text(encoding='utf-8').strip()
        au = audit_results.get(n, {})
        badge = f"texts={au.get('total_texts', 0)} · clipped={len(au.get('clipped', []))} · overlaps={len(au.get('overlaps', []))}"
        cards.append(f"""
        <section style="margin:28px 0;padding:18px;border:1px solid #e5e7eb;border-radius:8px;background:#fff;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <strong style="font-size:16px;">{n.upper()}</strong>
            <span style="font-size:12px;color:#4b5563;">{badge} · <a href="{n}.pdf">PDF</a> · <a href="{n}.svg">SVG</a> · <a href="{n}.png">PNG (600 dpi)</a></span>
          </div>
          <img src="{n}.png" style="width:100%;max-width:960px;border:1px solid #f3f4f6;display:block;margin:0 auto;" />
          <pre style="white-space:pre-wrap;font-family:sans-serif;font-size:12px;color:#374151;margin-top:12px;line-height:1.45;">{cap}</pre>
        </section>
        """)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NMI Figure Suite v6</title></head>
<body style="max-width:1040px;margin:24px auto;padding:0 16px;font-family:Liberation Sans,Arial,sans-serif;background:#f9fafb;color:#111827;">
  <h1>Nature Machine Intelligence — Publication Figure Suite (v6)</h1>
  <p style="color:#4b5563;font-size:13px;">180 mm double-column width · Liberation Sans (Arial-metric) · Okabe–Ito colorblind-safe palette · 600 dpi PNG + editable vector PDF/SVG + source CSVs.</p>
  {''.join(cards)}
</body></html>
"""
    (out / 'review.html').write_text(html, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', default='')
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    want = [x.strip() for x in args.only.split(',') if x.strip()] or list(BUILDERS.keys())

    # Hook save_figure to automatically run the pixel-exact text-collision auditor right before saving!
    audit_results = {}
    orig_save = style.save_figure

    def audited_save(fig, out_dir, name, caption):
        res = layout_audit.audit_figure(fig, name)
        audit_results[name] = res
        print(
            f"[AUDIT {name}] texts={res['total_texts']} clipped={len(res['clipped'])} overlaps={len(res['overlaps'])}",
            flush=True,
        )
        for s, bb in res['clipped'][:8]:
            print(f"  CLIPPED: {s!r} bbox={bb}", flush=True)
        for s1, s2, area, pct in res['overlaps'][:12]:
            print(f"  OVERLAP ({pct}%, {area} px^2): {s1!r}  <-->  {s2!r}", flush=True)
        orig_save(fig, out_dir, name, caption)

    # Monkeypatch across submodules
    import scripts.nmi_v6.fig1_fig2 as m12
    import scripts.nmi_v6.fig3_fig4 as m34
    import scripts.nmi_v6.fig5_fig6 as m56
    style.save_figure = audited_save
    m12.save_figure = audited_save
    m34.save_figure = audited_save
    m56.save_figure = audited_save

    for name in want:
        print(f'Building {name} ...', flush=True)
        BUILDERS[name](out)

    (out / 'layout_audit.json').write_text(json.dumps(audit_results, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_gallery(out, want, audit_results)
    print(f'All done -> {out}', flush=True)


if __name__ == '__main__':
    main()
