"""Riemann 'Hole Hunter' Falsifier Suite — Adversarial Mutation Testing for Physics Kernel.

Builds a clean, art-directed 3-slide mini HTML deck (with gradients, cards, inline
SVG vector figure, raster hero image, decorative watermark, and mock bundle.json)
that passes `physics_kernel.verify_deck` with 0 violations, then systematically
injects 10 distinct failure modes one-by-one and verifies 10/10 detection.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from studio.physics_kernel import verify_deck


def _generate_hero_and_glare_assets(assets_dir: Path) -> None:
    """Create deterministic sharp hero raster PNG and a high-contrast snow/glare photo PNG."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean sharp hero mountain/observatory illustration (640x420)
    w, h = 640, 420
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    sky_r = np.clip(28 + 38 * (y_grid / h), 0, 255)
    sky_g = np.clip(54 + 52 * (y_grid / h), 0, 255)
    sky_b = np.clip(74 + 58 * (y_grid / h), 0, 255)
    rgb = np.stack([sky_r, sky_g, sky_b], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Crisp geometric mountain ridges + observatory tower + laser beam for high sharpness
    draw.polygon([(0, 360), (180, 170), (370, 310), (520, 145), (640, 290), (640, 420), (0, 420)], fill=(32, 43, 56))
    draw.polygon([(80, 420), (290, 215), (470, 420)], fill=(48, 63, 79))
    for step in range(0, 640, 32):
        draw.line([(step, 380), (step + 16, 420)], fill=(212, 180, 72), width=2)
    draw.rectangle([502, 112, 538, 148], fill=(239, 228, 223), outline=(43, 36, 34), width=2)
    draw.line([(538, 126), (120, 290)], fill=(212, 104, 57), width=4)
    img.save(assets_dir / "hero_clock.png", format="PNG")

    # 2. High-contrast dark-and-bright-white photo patch for Case 5 (NOISY_TEXT_BG / LOW_CONTRAST)
    gw, gh = 640, 360
    glare = np.zeros((gh, gw, 3), dtype=np.uint8)
    # Alternating dark shadow bars (RGB ~15) and bright white snow glare patches (RGB ~252)
    stripe = ((x_grid[:gh, :gw] // 22 + y_grid[:gh, :gw] // 36) % 2 == 0)
    glare[stripe] = [252, 252, 250]
    glare[~stripe] = [16, 20, 26]
    # Add a bright glare core right across the middle banner region
    glare[130:230, 220:590] = 253
    glare[130:230, 60:220] = 14
    Image.fromarray(glare, mode="RGB").save(assets_dir / "glare_photo.png", format="PNG")


BASELINE_BUNDLE: dict[str, Any] = {
    "slug": "adversarial_mock",
    "title": "Mountain-Top Optical Clocks & Gravitational Redshift",
    "duration_s": 2067.0,
    "style_class": "NATIVE_STYLE",
    "domain": "physics-paper-animation",
    "summary": (
        "NIST physicists transport an ytterbium optical lattice clock to Mount Blue Sky at 4,326 m "
        "and compare tick rates over a free-space laser link with Boulder at 1,655 m, resolving "
        "a gravitational frequency shift of 2.885e-13 and 1,420 femtosecond comb stability."
    ),
    "chapters": [
        {
            "index": 1,
            "title": "Chapter 1: Altitude & Time",
            "start_s": 0.0,
            "end_s": 980.0,
            "sections": [
                {
                    "id": "s01",
                    "title": "Mount Blue Sky optical clock comparison",
                    "start_s": 45.0,
                    "end_s": 420.0,
                    "frame_time_s": 142.0,
                    "triage": "KEEP_HERO",
                    "sharpness": 420.5,
                    "graphic_score": 0.05,
                    "bullets": [
                        "Summit laboratory sits at 4,326 m elevation above sea level",
                        "Reference ytterbium clock in Boulder operates at 1,655 m",
                        "Predicted fractional shift equals 2.885 × 10^-13 per second",
                        "Optical comb locks 518 THz carrier across 1,420 phase cycles",
                    ],
                    "transcript": (
                        "At 4,326 meters on Mount Blue Sky compared with 1,655 meters in Boulder, "
                        "clocks drift by 25 nanoseconds per day, matching 2.885 times 10 to the minus 13 "
                        "across 518 terahertz optical transitions and 1,420 locked comb teeth."
                    ),
                    "ocr_text": "4326 m | 1655 m | 518 THz | 1420 | 25 ns",
                    "numbers": ["4,326 m", "1,655 m", "2.885", "518 THz", "1,420", "25 ns"],
                }
            ],
        }
    ],
}


BASELINE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Optical Clocks &amp; Gravitational Redshift</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    margin: 0;
    background: #171b21;
    font-family: "Switzer", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #f6f2ea;
  }
  section.slide {
    position: relative;
    width: 1920px;
    height: 1080px;
    overflow: hidden;
    padding: 72px 88px;
  }
  .slide-cover {
    background: linear-gradient(135deg, #24484b 0%, #3b6b6e 55%, #2b3c4d 100%);
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 56px;
    align-items: center;
  }
  .slide-cards {
    background: #efe4df;
    color: #2b2422;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .slide-vector {
    background: #232936;
    color: #f6f2ea;
    display: grid;
    grid-template-columns: 0.9fr 1.1fr;
    gap: 56px;
    align-items: center;
  }
  .watermark {
    position: absolute;
    right: -20px;
    bottom: -45px;
    font-size: 260px;
    font-weight: 800;
    color: rgba(255, 255, 255, 0.05);
    pointer-events: none;
    user-select: none;
  }
  .kicker {
    display: inline-block;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 8px 16px;
    border-radius: 999px;
    background: #d4b448;
    color: #1e1816;
    margin-bottom: 24px;
  }
  h1.hero-title {
    font-family: "Noto Serif", Georgia, serif;
    font-size: 62px;
    line-height: 1.14;
    margin-bottom: 24px;
    color: #f6f2ea;
  }
  p.lead {
    font-size: 25px;
    line-height: 1.5;
    color: #f0ece1;
    max-width: 820px;
  }
  .hero-frame {
    background: #f6f2ea;
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
  }
  .hero-frame img {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 10px;
  }
  .hero-caption {
    margin-top: 12px;
    font-size: 18px;
    color: #2b2422;
    font-weight: 600;
  }
  .section-head h2 {
    font-family: "Noto Serif", Georgia, serif;
    font-size: 48px;
    line-height: 1.18;
    color: #2b2422;
    margin-bottom: 12px;
  }
  .section-head p.sub {
    font-size: 22px;
    color: #4f433d;
  }
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 32px;
    margin-top: 32px;
  }
  .card {
    background: #fffaf5;
    border: 2px solid #d8c8be;
    border-radius: 18px;
    padding: 32px;
    box-shadow: 0 8px 22px rgba(43, 36, 34, 0.08);
  }
  .card .metric {
    font-size: 52px;
    font-weight: 800;
    color: #7f2e29;
    margin-bottom: 12px;
  }
  .card h3 {
    font-size: 25px;
    color: #2b2422;
    margin-bottom: 10px;
  }
  .card p {
    font-size: 20px;
    line-height: 1.45;
    color: #3d332f;
  }
  .footer-bar {
    display: flex;
    justify-content: space-between;
    font-size: 18px;
    color: #4f433d;
    padding-top: 16px;
    border-top: 1px solid #cbb9ae;
  }
  .bullet-stack {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 20px;
    margin-top: 24px;
  }
  .bullet-stack li {
    background: #2f3747;
    border-left: 5px solid #d4b448;
    padding: 18px 22px;
    border-radius: 10px;
    font-size: 22px;
    line-height: 1.4;
    color: #f6f2ea;
  }
  .svg-panel {
    background: #1b202b;
    border: 1px solid #3c465c;
    border-radius: 20px;
    padding: 28px;
  }
</style>
</head>
<body>

<!-- Slide 1: Cover Hero -->
<section class="slide slide-cover" data-layout="hero-cover">
  <div class="watermark" data-decorative="true" aria-hidden="true">GR</div>
  <div class="hero-copy">
    <span class="kicker">Chapter 1 · 02:22</span>
    <h1 class="hero-title">Testing General Relativity at Mountain Scale</h1>
    <p class="lead">Comparing ytterbium optical clocks between Boulder (1,655 m) and Mount Blue Sky (4,326 m) isolates gravitational time dilation of <strong>25 ns</strong> per day.</p>
  </div>
  <div class="hero-frame" data-card="true">
    <img id="hero-img" src="assets/hero_clock.png" alt="Optical clock laser link">
    <div class="hero-caption">Free-space laser link locks 518 THz optical ticks across altitude.</div>
  </div>
</section>

<!-- Slide 2: 3-Card Quantitative Breakdown -->
<section class="slide slide-cards" data-layout="metrics-3card">
  <div class="section-head">
    <h2>Three Pillars of the Altitude Clock Experiment</h2>
    <p class="sub">Every optical measurement traces directly to calibrated frequency comb telemetry.</p>
  </div>
  <div class="cards-grid" id="cards-grid">
    <div class="card" id="card-1" data-card="true">
      <div class="metric">4,326 m</div>
      <h3>Summit Observatory</h3>
      <p id="card-1-desc">Transportable ytterbium lattice clock stabilised inside thermal shielding at Mount Blue Sky.</p>
    </div>
    <div class="card" id="card-2" data-card="true">
      <div class="metric">518 THz</div>
      <h3>Optical Carrier</h3>
      <p id="card-2-desc">Laser pendulum oscillates five orders of magnitude faster than microwave cesium standards.</p>
    </div>
    <div class="card" id="card-3" data-card="true">
      <div class="metric" data-derived="true">2.67 km</div>
      <h3>Vertical Baseline</h3>
      <p id="card-3-desc">Elevation delta above the 1,655 m Boulder lab drives a 2.885 × 10<sup>-13</sup> fractional shift.</p>
    </div>
  </div>
  <div class="footer-bar">
    <span>Veritasium · Optical Relativity Benchmark</span>
    <span>04:10 – 14:20</span>
  </div>
</section>

<!-- Slide 3: Vector Diagram + Concise Takeaways -->
<section class="slide slide-vector" data-layout="split-vector">
  <div class="left-col">
    <span class="kicker">Frequency Comb · 12:45</span>
    <h1 class="hero-title" style="font-size: 48px;">Counting Light Waves Without Losing One Cycle</h1>
    <ul class="bullet-stack" id="takeaway-list">
      <li>Femtosecond comb bridges 518 THz optical light down to countable radio electronics.</li>
      <li>Two-way free-space link cancels atmospheric turbulence across 1,420 locked intervals.</li>
      <li>Measured slope confirms Einstein gravitational redshift predictions in real time.</li>
    </ul>
  </div>
  <div class="svg-panel" data-card="true">
    <svg viewBox="0 0 680 440" width="100%" height="420" role="img" aria-label="Redshift slope chart">
      <rect x="20" y="20" width="640" height="400" rx="14" fill="#161a24" stroke="#394359" stroke-width="2"/>
      <line x1="90" y1="350" x2="610" y2="350" stroke="#9aa5b8" stroke-width="2"/>
      <line x1="90" y1="70" x2="90" y2="350" stroke="#9aa5b8" stroke-width="2"/>
      <line x1="90" y1="280" x2="610" y2="280" stroke="#2c3548" stroke-width="1" stroke-dasharray="6 6"/>
      <line x1="90" y1="200" x2="610" y2="200" stroke="#2c3548" stroke-width="1" stroke-dasharray="6 6"/>
      <line x1="90" y1="120" x2="610" y2="120" stroke="#2c3548" stroke-width="1" stroke-dasharray="6 6"/>
      <polyline points="100,335 220,282 340,228 460,172 590,112" fill="none" stroke="#d46839" stroke-width="5"/>
      <circle cx="100" cy="335" r="7" fill="#d4b448"/>
      <circle cx="220" cy="282" r="7" fill="#d4b448"/>
      <circle cx="340" cy="228" r="7" fill="#d4b448"/>
      <circle cx="460" cy="172" r="7" fill="#d4b448"/>
      <circle cx="590" cy="112" r="7" fill="#d4b448"/>
      <text x="105" y="96" fill="#f6f2ea" font-size="20" font-weight="700">Accumulated Clock Offset (25 ns / day)</text>
      <text x="275" y="392" fill="#d8dee9" font-size="18">Elapsed Integration Window</text>
    </svg>
  </div>
</section>

</body>
</html>
"""


def build_baseline_deck(work_dir: Path) -> tuple[Path, Path]:
    """Write the clean 3-slide mini deck, assets, and mock bundle.json into `work_dir`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    _generate_hero_and_glare_assets(work_dir / "assets")
    deck_path = work_dir / "deck.html"
    bundle_path = work_dir / "bundle.json"
    deck_path.write_text(BASELINE_HTML, encoding="utf-8")
    bundle_path.write_text(json.dumps(BASELINE_BUNDLE, indent=2, ensure_ascii=False), encoding="utf-8")
    return deck_path, bundle_path


# ---------------------------------------------------------------------------
# 10 Adversarial Failure Mode Injectors
# ---------------------------------------------------------------------------

def _mut_1_right_headline_overflow(html: str) -> str:
    target = '<h1 class="hero-title">Testing General Relativity at Mountain Scale</h1>'
    replacement = (
        '<h1 class="hero-title" style="white-space: nowrap; font-size: 74px;">'
        'Testing General Relativity at Mountain Scale With Ultra-Long Unwrapped Headline Overflow'
        '</h1>'
    )
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_2_bottom_bullet_overflow(html: str) -> str:
    target = "<li>Measured slope confirms Einstein gravitational redshift predictions in real time.</li>"
    extra = (
        target
        + "\n      <li>Fourth stacked bullet pushes deeper toward the lower boundary of the 1080px slide canvas.</li>"
        + "\n      <li>Fifth stacked bullet continues expanding vertical flow toward the bottom frame limit.</li>"
        + "\n      <li>Sixth stacked bullet adds further vertical height inside the left narrative column.</li>"
        + "\n      <li>Seventh stacked bullet forces the column past the safe margin threshold at y=1066.</li>"
        + "\n      <li>Eighth stacked bullet spills well beyond the bottom edge of the 1920x1080 slide viewport.</li>"
        + "\n      <li>Ninth stacked bullet confirms unmistakable bottom-edge vertical text overflow.</li>"
    )
    assert target in html
    return html.replace('align-items: center;\n  }\n  .watermark', 'align-items: start;\n  }\n  .watermark', 1).replace(target, extra, 1)


def _mut_3_overlapping_text_boxes(html: str) -> str:
    target = '<p class="sub">Every optical measurement traces directly to calibrated frequency comb telemetry.</p>'
    replacement = (
        '<p class="sub" style="margin-top: -46px; font-size: 30px; font-weight: 700;">'
        'Colliding subtitle directly overlaps the section headline glyphs above it.'
        '</p>'
    )
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_4_low_contrast_cream_on_cream(html: str) -> str:
    target = '<p id="card-1-desc">Transportable ytterbium lattice clock stabilised inside thermal shielding at Mount Blue Sky.</p>'
    replacement = (
        '<p id="card-1-desc" style="color: #f3ece4;">'
        'Transportable ytterbium lattice clock stabilised inside thermal shielding at Mount Blue Sky.'
        '</p>'
    )
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_5_white_text_over_bright_photo_patch(html: str) -> str:
    target = '<img id="hero-img" src="assets/hero_clock.png" alt="Optical clock laser link">'
    replacement = (
        '<div style="position: relative;">'
        '<img id="hero-img" src="assets/glare_photo.png" alt="High glare snow photo">'
        '<div style="position: absolute; left: 28px; top: 145px; right: 28px; color: #ffffff; '
        'font-size: 24px; font-weight: 700;">'
        'Un-plated white caption directly over bright white snow glare patch'
        '</div>'
        '</div>'
    )
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_6_broken_img_src(html: str) -> str:
    target = 'src="assets/hero_clock.png"'
    replacement = 'src="assets/nonexistent_broken_frame_404.png"'
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_7_todo_sorry_placeholder(html: str) -> str:
    target = "<h3>Optical Carrier</h3>"
    replacement = "<h3>TODO: Insert Optical Carrier Metric</h3>"
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_8_clipped_overflow_hidden_box(html: str) -> str:
    target = '<p id="card-2-desc">Laser pendulum oscillates five orders of magnitude faster than microwave cesium standards.</p>'
    replacement = (
        '<div style="height: 48px; overflow: hidden;">'
        '<p id="card-2-desc">Laser pendulum oscillates five orders of magnitude faster than microwave cesium standards, '
        'and this extra explanation is silently truncated inside a fixed-height overflow:hidden text container '
        'that cuts off the third and fourth lines of body copy.</p>'
        '</div>'
    )
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_9_hallucinated_5digit_number(html: str) -> str:
    target = "across 1,420 locked intervals."
    replacement = "across 84729 locked intervals."
    assert target in html
    return html.replace(target, replacement, 1)


def _mut_10_offcanvas_negative_x_element(html: str) -> str:
    target = '<div class="cards-grid" id="cards-grid">'
    replacement = (
        '<div class="card" style="position: absolute; left: -135px; top: 420px; width: 240px; padding: 16px;">'
        'Off-canvas negative-x card'
        '</div>\n  <div class="cards-grid" id="cards-grid">'
    )
    assert target in html
    return html.replace(target, replacement, 1)


ADVERSARIAL_CASES: list[dict[str, Any]] = [
    {
        "id": 1,
        "slug": "right_edge_headline_overflow",
        "description": "Right-edge headline overflow past x=1906",
        "expected_codes": {"BOUNDS_OVERFLOW"},
        "mutate": _mut_1_right_headline_overflow,
    },
    {
        "id": 2,
        "slug": "bottom_bullet_overflow",
        "description": "Bottom bullet stack overflow past y=1066",
        "expected_codes": {"BOUNDS_OVERFLOW"},
        "mutate": _mut_2_bottom_bullet_overflow,
    },
    {
        "id": 3,
        "slug": "overlapping_text_boxes",
        "description": "Overlapping distinct leaf text boxes (>8% area)",
        "expected_codes": {"TEXT_COLLISION"},
        "mutate": _mut_3_overlapping_text_boxes,
    },
    {
        "id": 4,
        "slug": "low_contrast_cream_on_cream",
        "description": "Low-contrast cream text (#f3ece4) on cream card (#fffaf5)",
        "expected_codes": {"LOW_CONTRAST"},
        "mutate": _mut_4_low_contrast_cream_on_cream,
    },
    {
        "id": 5,
        "slug": "white_text_over_bright_photo_patch",
        "description": "White text directly over bright white photo patch (NOISY_TEXT_BG / LOW_CONTRAST)",
        "expected_codes": {"NOISY_TEXT_BG", "LOW_CONTRAST"},
        "mutate": _mut_5_white_text_over_bright_photo_patch,
    },
    {
        "id": 6,
        "slug": "broken_img_src",
        "description": "Broken visible <img> asset src",
        "expected_codes": {"BROKEN_ASSET_OR_SORRY"},
        "mutate": _mut_6_broken_img_src,
    },
    {
        "id": 7,
        "slug": "todo_placeholder_sorry",
        "description": "TODO placeholder ('sorry' axiom)",
        "expected_codes": {"BROKEN_ASSET_OR_SORRY"},
        "mutate": _mut_7_todo_sorry_placeholder,
    },
    {
        "id": 8,
        "slug": "clipped_overflow_hidden_box",
        "description": "Clipped overflow:hidden fixed-height text container",
        "expected_codes": {"BOUNDS_OVERFLOW"},
        "mutate": _mut_8_clipped_overflow_hidden_box,
    },
    {
        "id": 9,
        "slug": "hallucinated_number_84729",
        "description": "Hallucinated 5-digit number 84729 against mock bundle.json",
        "expected_codes": {"UNGROUNDED_NUMBER"},
        "mutate": _mut_9_hallucinated_5digit_number,
    },
    {
        "id": 10,
        "slug": "offcanvas_negative_x_element",
        "description": "Off-canvas negative-x element (x < 0)",
        "expected_codes": {"BOUNDS_OVERFLOW"},
        "mutate": _mut_10_offcanvas_negative_x_element,
    },
]


def run_adversarial_suite(work_dir: Path | None = None, keep_artifacts: bool = False) -> dict[str, Any]:
    """Execute baseline verification + all 10 adversarial mutations."""
    owns_temp = work_dir is None
    base_dir = Path(tempfile.mkdtemp(prefix="kernel_falsifier_")) if owns_temp else Path(work_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    try:
        clean_dir = base_dir / "00_clean_baseline"
        clean_deck, clean_bundle = build_baseline_deck(clean_dir)
        baseline_report = verify_deck(
            clean_deck,
            bundle_path=clean_bundle,
            out_dir=clean_dir,
            export_pdf=True,
            strict_grounding=True,
        )

        case_results: list[dict[str, Any]] = []
        caught_count = 0

        for case in ADVERSARIAL_CASES:
            c_dir = base_dir / f"{case['id']:02d}_{case['slug']}"
            c_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(clean_dir / "assets", c_dir / "assets", dirs_exist_ok=True)
            mut_html = case["mutate"](BASELINE_HTML)
            mut_deck = c_dir / "deck.html"
            mut_deck.write_text(mut_html, encoding="utf-8")

            rep = verify_deck(
                mut_deck,
                bundle_path=clean_bundle,
                out_dir=c_dir,
                export_pdf=False,
                strict_grounding=True,
            )
            found_codes = {v["code"] for v in rep["violations"]}
            matched_codes = sorted(found_codes & case["expected_codes"])
            diag_files = sorted((c_dir / "diagnostics").glob("slide_*_defect.png")) if (c_dir / "diagnostics").is_dir() else []
            caught = (not rep["passed"]) and bool(matched_codes) and len(diag_files) > 0
            if caught:
                caught_count += 1

            first_matching = next(
                (v for v in rep["violations"] if v["code"] in case["expected_codes"]),
                rep["violations"][0] if rep["violations"] else None,
            )
            case_results.append(
                {
                    "id": case["id"],
                    "slug": case["slug"],
                    "description": case["description"],
                    "caught": caught,
                    "expected_codes": sorted(case["expected_codes"]),
                    "found_codes": sorted(found_codes),
                    "matched_codes": matched_codes,
                    "violation_count": len(rep["violations"]),
                    "diagnostic_pngs": len(diag_files),
                    "sample_violation": first_matching,
                }
            )

        summary = {
            "baseline_passed": baseline_report["passed"],
            "baseline_violations": baseline_report["violations"],
            "baseline_pdf_exists": bool(baseline_report.get("pdf_path") and Path(baseline_report["pdf_path"]).is_file()),
            "total_cases": len(ADVERSARIAL_CASES),
            "caught_cases": caught_count,
            "pass_all": bool(baseline_report["passed"]) and (caught_count == len(ADVERSARIAL_CASES)),
            "results": case_results,
        }
        return summary
    finally:
        if owns_temp and not keep_artifacts:
            shutil.rmtree(base_dir, ignore_errors=True)


def main() -> None:
    print("=== Riemann 'Hole Hunter' Adversarial Falsifier Suite ===")
    summary = run_adversarial_suite()
    b_status = "PASS (0 violations, PDF exported)" if (summary["baseline_passed"] and summary["baseline_pdf_exists"]) else "FAIL"
    print(f"[Baseline] Clean 3-slide Studio Deck -> {b_status}")
    if not summary["baseline_passed"]:
        for v in summary["baseline_violations"]:
            print(f"   Unexpected baseline violation: [Slide {v['slide']}] {v['code']} — {v['message']}")

    print("-" * 92)
    for r in summary["results"]:
        tag = "CAUGHT" if r["caught"] else "MISSED"
        sv = r["sample_violation"]
        detail = f"[Slide {sv['slide']:02d} | {','.join(r['matched_codes'])}] {sv['message'][:72]}" if sv else "NONE"
        print(f"Case {r['id']:02d} ({tag:6s}) {r['description']:44.44s} -> {detail}")
    print("-" * 92)
    print(
        f"Summary: Baseline={'PASS' if summary['baseline_passed'] else 'FAIL'} | "
        f"Adversarial Mutations Caught: {summary['caught_cases']}/{summary['total_cases']}"
    )
    sys.exit(0 if summary["pass_all"] else 1)


if __name__ == "__main__":
    main()
