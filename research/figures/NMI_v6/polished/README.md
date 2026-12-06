# Aerial-to-vascular navigation figures

[Editable PowerPoint with grouped panels](NMI-navigation-modules.pptx) · [Opening figure](fig1.svg) · [Six-figure PDF](navigation-figures.pdf) · [English figure legends](captions.md)

| Figure | Subject | Editable vector | Print PDF |
| --- | --- | --- | --- |
| 1 | Aerial planning and vascular navigation | [SVG](fig1.svg) | [PDF](fig1.pdf) |
| 2 | Policy architecture and learning | [SVG](fig2.svg) | [PDF](fig2.pdf) |
| 3 | Anatomy and case replays | [SVG](fig3.svg) | [PDF](fig3.pdf) |
| 4 | Flow, telemetry and particle load | [SVG](fig4.svg) | [PDF](fig4.pdf) |
| 5 | Cluster count and passage control | [SVG](fig5.svg) | [PDF](fig5.pdf) |
| 6 | Physical validation plan and simulation reference | [SVG](fig6.svg) | [PDF](fig6.pdf) |

Run `python plates.py` from this directory with Python 3.10+, NumPy, Matplotlib, lxml, PyMuPDF, Inkscape and Liberation Sans installed. It produces six editable SVGs, their print PDFs, 300 dpi PNG previews and the combined PDF. Finished artwork is 180 mm wide. Charts read the adjacent v6 CSVs. Measured anatomical projections, replay geometry, clearance profiles and intervention intervals use the corresponding vector layers from the adjacent v6 SVGs.

The opening aerial and vascular scenes are original conceptual diagrams. Panel 1d uses the archived simulated coronary task. Panel 5a compares fixed-count replays. In the source run for task 69916a1c4e74, the proposed arm selected two clusters, as recorded in [the frozen configuration runs](../../../NMI_V3/CONFIGURATION_RESULTS/test_runs.jsonl). The v6 caption incorrectly assigned that designation to three clusters. Panel 5c groups all frozen tasks by the selected count. Panel 6 distinguishes simulation from planned benchtop measurements.

The visual sequence takes the task-first approach of [An et al., Nature Machine Intelligence (2026)](https://www.nature.com/articles/s42256-026-01252-6). Figure preparation follows the journal’s [artwork guidance](https://www.nature.com/natmachintell/submission-guidelines/aip-and-formatting).
