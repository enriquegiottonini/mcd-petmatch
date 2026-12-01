"""The README must not drift away from the project: its files must exist, its table of contents
must point at real headings, and its headline numbers must match the reports the pipeline wrote."""

import json
import re

from petmatch.config import ROOT

README = (ROOT / "README.md").read_text()


def _report(name):
    return json.loads((ROOT / "reports" / name).read_text())


def _cell(sets, name):
    clean = sets[name]["clean"]
    return f"{clean['recall@1']:.3f} / {clean['mAP']:.3f}"


def test_every_local_image_and_link_exists():
    targets = re.findall(r"\]\(([^)]+)\)", README)
    local = [t for t in targets if not t.startswith(("http://", "https://", "#", "mailto:"))]
    assert local, "expected local links (images in docs/img/)"
    missing = [t for t in local if not (ROOT / t).exists()]
    assert not missing, f"README points at files that do not exist: {missing}"


def test_table_of_contents_points_at_real_headings():
    def slug(heading):  # GitHub's anchor rule: lowercase, drop punctuation, spaces to hyphens
        return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")

    anchors = {slug(h) for h in re.findall(r"^## (.+)$", README, re.M)}
    toc = re.findall(r"\]\(#([^)]+)\)", README)
    assert toc and not [a for a in toc if a not in anchors]


def test_results_table_matches_the_reports():
    color = _report("metrics_color_hist.json")["sets"]
    pre = _report("metrics_pretrained.json")["sets"]
    dfn = _report("metrics_dfn_only.json")["sets"]
    dfn_head = _report("metrics_dfn_on_head_crops.json")["sets"]
    full = _report("metrics_pf_full.json")["sets"]
    full_head = _report("metrics_pf_full_on_head_crops.json")["sets"]
    main = _report("metrics.json")["sets"]

    rows = [
        f"| Histograma de color (sin aprendizaje) | {_cell(color, 'dogfacenet_val')} | "
        f"{_cell(color, 'petfinder')} | {_cell(color, 'petfinder_head')} |",
        f"| DINOv2-small sin ajustar | {_cell(pre, 'dogfacenet_val')} | "
        f"{_cell(pre, 'petfinder')} | {_cell(pre, 'petfinder_head')} |",
        f"| Ajustado solo con DogFaceNet | {_cell(dfn, 'dogfacenet_val')} | "
        f"{_cell(dfn, 'petfinder')} | {_cell(dfn_head, 'petfinder_head')} |",
        f"| + PetFinder, fotos completas | {_cell(full, 'dogfacenet_val')} | "
        f"{_cell(full, 'petfinder')} | {_cell(full_head, 'petfinder_head')} |",
        "| **+ PetFinder, cabezas recortadas (publicado)** | "
        f"**{_cell(main, 'dogfacenet_val')}** | "
        f"**{_cell(main, 'petfinder')}** | **{_cell(main, 'petfinder_head')}** |",
    ]
    for row in rows:
        assert row in README, f"README results table is out of date; expected row:\n{row}"


def test_opening_claim_matches_the_published_model():
    r1 = _report("metrics.json")["sets"]["petfinder_head"]["clean"]["recall@1"]
    assert f"{round(r1 * 100)} de cada 100" in README


def test_figures_are_numbered_in_order():
    numbers = [int(n) for n in re.findall(r"^\*Figura (\d+)\.", README, re.M)]
    assert numbers == list(range(1, len(numbers) + 1))
