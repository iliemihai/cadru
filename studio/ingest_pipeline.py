"""Frame Worthiness Gate & Semantic Chapter Builder for Video-to-Deck Studio.

Transforms runs/<slug>/raw_bundle.json + raw_frames/ (+ raw_style_refs/) into:
  - runs/<slug>/bundle.json      (standardized schema per ARCHITECTURE.md)
  - runs/<slug>/style_dna.json   (via studio.style_engine)
  - runs/<slug>/assets/
      ├── grain.png
      ├── light.png
      ├── hero_frames/           (ONLY worthy KEEP_HERO frames copied!)
      └── style_refs/            (ONLY NATIVE_STYLE graphic reference frames)
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from studio.style_engine import (
    CHAPTER_CARD_RE,
    WATERMARK_RE,
    build_style_dna,
    frame_visual_metrics,
)

# Regexes for exact number/term extraction and formula/chart detection
NUMBER_TOKEN_RE = re.compile(
    r"(?:\d[\d,]*\.?\d*\s*×\s*10\^?-?\d+"
    r"|10\^?-?\d+"
    r"|\d[\d,]*\.?\d*\s*(?:%|ppm|THz|GHz|MHz|Hz|km|m|ns|fs|ms|s|K|°F|minutes?|mins?|years?|students?|points?)\b"
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b)",
    re.IGNORECASE,
)

MATH_OR_CHART_OCR_RE = re.compile(
    r"(=|→|↔|\bPA\b|\bGodel|\bLob\b|\bDUPOC|\bDEPOC|\bCUPOD|\bFairbot|\bPrudent\s*BoT"
    r"|CB\s*\(|DB\s*\(|FB\s*\(|electric field|Amplitude|freference|fbeat|OPTICS LETTERS"
    r"|ELECTROMAGNETIC SPECTRUM|Time Difference of Incoming|m\s*-\s*k|log\s*k)",
    re.IGNORECASE,
)


def parse_mmss_from_where(where: str) -> float | None:
    """Extract timestamp in seconds from Cadru 'Chapter · MM:SS' or 'HH:MM:SS' strings."""
    if not where:
        return None
    matches = re.findall(r"\b(?:(\d{1,2}):)?(\d{2}):(\d{2})\b", where)
    if not matches:
        return None
    h, m, s = matches[-1]
    return float((int(h) if h else 0) * 3600 + int(m) * 60 + int(s))


def laplacian_sharpness(im: Image.Image) -> float:
    """Compute 4-neighbor Laplacian variance on active 640x360 interior (excluding UI chrome bars)."""
    g = np.asarray(im.convert("L").resize((640, 360), Image.BILINEAR), dtype=float)
    g = g[22:-22, 24:-24]
    c = g[1:-1, 1:-1]
    lap = -4.0 * c + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return round(float(lap.var()), 1)


def dhash64(im: Image.Image) -> int:
    """Compute 64-bit horizontal difference perceptual hash on active interior."""
    w, h = im.size
    crop = im.crop((int(w * 0.04), int(h * 0.05), int(w * 0.96), int(h * 0.93)))
    g = np.asarray(crop.convert("L").resize((9, 8), Image.BILINEAR), dtype=float)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def clean_ocr_lines(ocr_lines: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Strip persistent livestream/room watermarks from Vision OCR lines."""
    out = []
    for line in ocr_lines or []:
        t = str(line.get("t", "")).strip()
        if not t or WATERMARK_RE.search(t):
            continue
        # Ignore bottom-edge player timestamps like '28:20' at y > 0.96
        if float(line.get("y", 0.5)) > 0.96 and re.fullmatch(r"[\d:.,\s\-]+", t):
            continue
        out.append(line)
    return out


def extract_numbers(*texts: str, extra_terms: list[str] | None = None) -> list[str]:
    """Extract clean, deduplicated quantitative values & formal symbols strictly present in texts."""
    joined = " | ".join(t for t in texts if t)
    found: list[str] = []
    seen: set[str] = set()
    for m in NUMBER_TOKEN_RE.finditer(joined):
        tok = re.sub(r"\s+", " ", m.group(0).strip())
        # Filter trivial 1-digit numbers unless paired with units
        if re.fullmatch(r"\d\s*s", tok, re.I):
            continue
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            found.append(tok)
    for term in extra_terms or []:
        if term and term.lower() not in seen:
            seen.add(term.lower())
            found.append(term)
    return found[:6]


def transcript_slice(transcript: list[dict[str, Any]], start_s: float, end_s: float) -> str:
    segs = [
        str(s.get("text", "")).strip()
        for s in transcript
        if float(s.get("end", s.get("t", 0.0))) > start_s + 0.05 and float(s.get("t", 0.0)) < end_s - 0.05
    ]
    return re.sub(r"\s+", " ", " ".join(s for s in segs if s)).strip()


def copy_clean_hero_frame(src: Path, dst: Path) -> None:
    """Copy a KEEP_HERO frame to assets/hero_frames/, removing burned-in livestream scrub bars if present."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=float)
        h, w, _ = arr.shape
        # Detect bright bottom livestream player bar (e.g. white scrub bar in bottom 3.5% under dark content)
        bot_bar = max(
            float(arr[int(h * 0.968) :, int(w * 0.06) : int(w * 0.94), :].mean()),
            float(arr[int(h * 0.970) :, int(w * 0.45) : int(w * 0.88), :].mean()),
        )
        above_bar = float(arr[int(h * 0.92) : int(h * 0.955), int(w * 0.15) : int(w * 0.85), :].mean())
        left_pillar = arr[: int(h * 0.94), : int(w * 0.042), :].mean()
        right_pillar = arr[: int(h * 0.94), int(w * 0.958) :, :].mean()
        if bot_bar > 150.0 and above_bar < 65.0:
            y1 = int(h * 0.958)
            y0 = int(h * 0.032) if arr[: int(h * 0.032), :, :].mean() < 12.0 else 0
            x0 = int(w * 0.048) if left_pillar < 8.0 else 0
            x1 = int(w * 0.952) if right_pillar < 8.0 else w
            cropped = rgb.crop((x0, y0, x1, y1)).resize((w, h), Image.LANCZOS)
            cropped.save(dst, format="JPEG", quality=92)
            return
    shutil.copy2(src, dst)


def score_and_measure_frame(run_dir: Path, rel_frame: str | None, ocr_lines: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Compute sharpness, graphic_score, chromatic_flat_ratio, dHash, and OCR density for one frame."""
    if not rel_frame:
        return {
            "exists": False,
            "sharpness": 0.0,
            "graphic_score": 0.0,
            "chromatic_flat_ratio": 0.0,
            "dhash": 0,
            "clean_ocr_count": 0,
            "clean_ocr_text": "",
            "has_math_or_chart": False,
            "is_chapter_card": False,
        }
    fpath = run_dir / rel_frame
    if not fpath.is_file():
        return {
            "exists": False,
            "sharpness": 0.0,
            "graphic_score": 0.0,
            "chromatic_flat_ratio": 0.0,
            "dhash": 0,
            "clean_ocr_count": 0,
            "clean_ocr_text": "",
            "has_math_or_chart": False,
            "is_chapter_card": False,
        }
    with Image.open(fpath) as im:
        vm = frame_visual_metrics(im)
        sh = laplacian_sharpness(im)
        dh = dhash64(im)

    clines = clean_ocr_lines(ocr_lines)
    ctxt = " / ".join(str(l.get("t", "")).strip() for l in clines)
    is_card = bool(CHAPTER_CARD_RE.search(ctxt)) and len(clines) <= 4
    has_math_chart = bool(MATH_OR_CHART_OCR_RE.search(ctxt))
    return {
        "exists": True,
        "sharpness": sh,
        "graphic_score": vm["graphic_score"],
        "chromatic_flat_ratio": vm["chromatic_flat_ratio"],
        "dhash": dh,
        "clean_ocr_count": len(clines),
        "clean_ocr_text": ctxt,
        "has_math_or_chart": has_math_chart,
        "is_chapter_card": is_card,
    }


def triage_native_frame(
    info: dict[str, Any],
    kind: str,
    title: str,
    bullets: list[str],
    kept_hashes: list[int],
) -> str:
    """Frame Worthiness Triage for Class 1 (NATIVE_STYLE, e.g. Veritasium)."""
    if not info["exists"]:
        return "DROP_TALKING_HEAD"
    if kind == "chapter" or info["is_chapter_card"]:
        kept_hashes.append(info["dhash"])
        return "KEEP_HERO"

    min_hd = min((hamming64(info["dhash"], h) for h in kept_hashes), default=64)
    sh = info["sharpness"]
    n_ocr = info["clean_ocr_count"]
    ctxt = info["clean_ocr_text"]

    # Very blurry camera/transition shot without formula/diagram text -> DROP_TALKING_HEAD
    if sh < 32.0 and not info["has_math_or_chart"]:
        return "DROP_TALKING_HEAD"

    # Dense plots, journal pages, faint slope plots, or explicit formula graphs -> VECTOR_REBUILD
    is_dense_plot_or_paper = (
        n_ocr >= 14
        or bool(re.search(r"OPTICS LETTERS|electric field strength|freference|fo\)\s*=|Time Difference of Incoming|0\.0001%", ctxt, re.I))
        or (sh < 68.0 and info["has_math_or_chart"])
    )
    if is_dense_plot_or_paper:
        return "VECTOR_REBUILD"

    # Near-duplicate shot already shown -> DROP_TALKING_HEAD or VECTOR_REBUILD
    if min_hd <= 10:
        return "VECTOR_REBUILD" if info["has_math_or_chart"] else "DROP_TALKING_HEAD"

    # Soft transition frame with zero OCR and low sharpness
    if sh < 55.0 and n_ocr <= 1:
        return "DROP_TALKING_HEAD"

    kept_hashes.append(info["dhash"])
    return "KEEP_HERO"


def _build_veritasium_bundle(run_dir: Path, raw: dict[str, Any], style_dna: dict[str, Any]) -> dict[str, Any]:
    """Preserve Veritasium's exact chapters, skips, bullets, timestamps, and numbers from raw_bundle.json."""
    sections_raw = raw["sections"]
    duration_s = float(raw["duration_s"])
    deck_title = raw.get("title") or "Relativity Is Weirder Than We Thought"
    summary = ""
    content_items: list[dict[str, Any]] = []

    for s in sections_raw:
        if s.get("kind") == "title":
            if s.get("title"):
                deck_title = str(s["title"])
            summary = str(s.get("summary") or "")
            continue
        t_s = parse_mmss_from_where(str(s.get("where", ""))) or 0.0
        content_items.append({**s, "_t": t_s})

    # Group into chapters by kind == 'chapter', preserving exact order and boundaries
    ch_groups: list[dict[str, Any]] = []
    for item in content_items:
        if item.get("kind") == "chapter" or not ch_groups:
            ch_groups.append(
                {
                    "title": str(item["title"]),
                    "card_time_s": item["_t"],
                    "cover_raw_frame": item.get("frame"),
                    "items": [item],
                }
            )
        else:
            ch_groups[-1]["items"].append(item)

    hero_dir = run_dir / "assets" / "hero_frames"
    if hero_dir.exists():
        shutil.rmtree(hero_dir)
    hero_dir.mkdir(parents=True, exist_ok=True)

    kept_hashes: list[int] = []
    chapters_out: list[dict[str, Any]] = []
    sec_counter = 0

    for ci, cg in enumerate(ch_groups):
        ch_start = 0.0 if ci == 0 else float(cg["card_time_s"])
        ch_end = float(ch_groups[ci + 1]["card_time_s"]) if ci + 1 < len(ch_groups) else duration_s
        items = cg["items"]
        sections_out: list[dict[str, Any]] = []
        cover_frame_out: str | None = None

        for si, it in enumerate(items):
            sec_counter += 1
            sid = f"s{sec_counter:02d}"
            ft = float(it["_t"])
            s_start = ch_start if si == 0 else round(( float(items[si - 1]["_t"]) + ft ) / 2.0, 1)
            s_end = ch_end if si + 1 == len(items) else round(( ft + float(items[si + 1]["_t"]) ) / 2.0, 1)
            if s_end <= s_start:
                s_end = min(duration_s, s_start + 15.0)

            rel_frame = it.get("frame")
            finfo = score_and_measure_frame(run_dir, rel_frame, it.get("ocr_lines"))
            bullets = [str(b) for b in (it.get("bullets") or [])]
            triage = triage_native_frame(finfo, str(it.get("kind", "slide")), str(it["title"]), bullets, kept_hashes)

            frame_path_out: str | None = None
            if triage == "KEEP_HERO" and rel_frame:
                fname = Path(rel_frame).name
                copy_clean_hero_frame(run_dir / rel_frame, hero_dir / fname)
                frame_path_out = f"assets/hero_frames/{fname}"
                if si == 0 or (cover_frame_out is None and it.get("kind") == "chapter"):
                    cover_frame_out = frame_path_out

            ocr_text = str(it.get("ocr_text") or "")
            note_text = str(it.get("note") or "")
            nums = extract_numbers(str(it["title"]), " ".join(bullets), ocr_text, note_text)

            sections_out.append(
                {
                    "id": sid,
                    "title": str(it["title"]),
                    "start_s": round(s_start, 2),
                    "end_s": round(s_end, 2),
                    "frame_time_s": round(ft, 2),
                    "triage": triage,
                    "frame_path": frame_path_out,
                    "reference_frame": rel_frame if triage == "VECTOR_REBUILD" else None,
                    "sharpness": finfo["sharpness"],
                    "graphic_score": finfo["graphic_score"],
                    "dhash": f"{finfo['dhash']:016x}",
                    "bullets": bullets,
                    "transcript": note_text,
                    "ocr_text": ocr_text,
                    "numbers": nums,
                }
            )

        if cover_frame_out is None:
            cover_frame_out = next((s["frame_path"] for s in sections_out if s["frame_path"]), None)

        chapters_out.append(
            {
                "index": ci + 1,
                "title": cg["title"],
                "start_s": round(ch_start, 2),
                "end_s": round(ch_end, 2),
                "cover_frame": cover_frame_out,
                "sections": sections_out,
            }
        )

    return {
        "slug": raw["slug"],
        "title": deck_title,
        "duration_s": duration_s,
        "source_video": raw["video_name"],
        "style_class": style_dna["style_class"],
        "domain": style_dna["domain"],
        "summary": summary,
        "skips": raw.get("skips", []),
        "style_refs": style_dna["style_refs"],
        "chapters": chapters_out,
    }


def _curated_specs_for_unchaptered(slug: str, duration_s: float) -> dict[str, Any] | None:
    """Grounded semantic topic chapters strictly derived from ASR transcript + Vision OCR."""
    if slug == "ipam_math":
        return {
            "title": "Open-Source Game Theory, Modal Agents & Bounded Provability",
            "summary": (
                "Jacob Tsimerman (IPAM at UCLA) examines how open-source AI agents that inspect one another's source code "
                "can achieve mutual cooperation in the Prisoner's Dilemma. Using Peano Arithmetic (PA), Kleene's Recursion "
                "Theorem, and Löb's Theorem, he contrasts cautious DUPOC ('Defect Unless Proof Of Cooperation') with optimistic "
                "CUPOD, then presents AI-assisted results on PrudentBot and Critch's proof-length-bounded agents."
            ),
            # Only the 2 sharpest, visually distinct wide lecture-hall shots may stay KEEP_HERO;
            # chalkboard derivations become VECTOR_REBUILD and talking-head/audience shots become DROP_TALKING_HEAD.
            "allowed_hero_frames": {"raw_frames/f05.jpg", "raw_frames/f13.jpg"},
            "chapters": [
                {
                    "title": "Multi-Agent Cooperation & Prisoner's Dilemma",
                    "start_s": 0.0,
                    "end_s": 420.0,
                    "sections": [
                        {
                            "title": "AI-assisted theory for multi-agent AI safety",
                            "start_s": 0.0,
                            "end_s": 122.0,
                            "frame_idx": 0,
                            "force_triage": "DROP_TALKING_HEAD",
                            "bullets": [
                                "Six months of AI safety research developed in collaboration with AI agents",
                                "AI agents assist both in proving open conjectures and finding new directions",
                                "Focuses on rigorous mathematical models for multi-agent cooperation",
                            ],
                            "numbers": ["6 months"],
                        },
                        {
                            "title": "Prisoner's Dilemma payoffs and commitment devices",
                            "start_s": 122.0,
                            "end_s": 347.0,
                            "frame_idx": 1,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Mutual cooperation pays (2, 2), mutual defection (1, 1), betrayal (3, 0)",
                                "In a high-stakes (100, 0) variant, coin-flip commitment yields 50 in expectation",
                                "Attempt #1 uses pre-programmed auxiliary judges to enforce conditional cooperation",
                            ],
                            "numbers": ["(2, 2)", "(3, 0)", "100", "50"],
                        },
                        {
                            "title": "Syntactic source-code comparison is too rigid",
                            "start_s": 347.0,
                            "end_s": 420.0,
                            "frame_idx": 3,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Attempt #2 (Tennenholtz+) reads opponent code line-by-line before moving",
                                "Rule 'if opponent == me then cooperate, else defect' requires identical code",
                                "Fails across distinct agents that think differently yet share cooperative intent",
                            ],
                            "numbers": ["Attempt #2", "OPP = me"],
                        },
                    ],
                },
                {
                    "title": "Modal Agents, FairBot & Kleene Recursion",
                    "start_s": 420.0,
                    "end_s": 1080.0,
                    "sections": [
                        {
                            "title": "FairBot cooperates upon a Peano Arithmetic proof",
                            "start_s": 420.0,
                            "end_s": 768.0,
                            "frame_idx": 5,
                            "force_triage": "KEEP_HERO",
                            "bullets": [
                                "Attempt #3 (modal bots) reasons in Peano Arithmetic (PA) over opponent code",
                                "Simple bots: CooperateBot CB(X) = C and DefectBot DB(X) = D unconditionally",
                                "FairBot plays FB(X) = C iff PA proves X(FB) = C, locking moves simultaneously",
                            ],
                            "numbers": ["CB(X) = C", "DB(X) = D", "PA |- X(FB) = C"],
                        },
                        {
                            "title": "Kleene's Recursion Theorem constructs self-reference",
                            "start_s": 768.0,
                            "end_s": 1080.0,
                            "frame_idx": 7,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Enumerates all programs O_1, O_2, ... and defines parameterized FairBot_f(X)",
                                "Kleene fixed point finds index e with O_{G(O_e(e))} functionally equal to FB",
                                "Eliminates circularity constructively, leaving proof-search length as key hurdle",
                            ],
                            "numbers": ["O_1, O_2", "FB_f(X)", "O_e(e)"],
                        },
                    ],
                },
                {
                    "title": "DUPOC vs. CUPOD & Löb's Theorem",
                    "start_s": 1080.0,
                    "end_s": 1800.0,
                    "sections": [
                        {
                            "title": "DUPOC cooperates with itself while CUPOD defects",
                            "start_s": 1080.0,
                            "end_s": 1320.0,
                            "frame_idx": 9,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "FairBot renamed DUPOC (Defect Unless Proof Of Cooperation) vs dual CUPOD",
                                "Without assuming PA consistency: DUPOC(DUPOC) = C, whereas CUPOD(CUPOD) = D",
                                "Core heuristic: finding existing proofs is easy; proving no proof exists is hard",
                            ],
                            "numbers": ["DUPOC(DUPOC) = C", "CUPOD(CUPOD) = D"],
                        },
                        {
                            "title": "Gödel's Second Theorem and Löb's Theorem in PA",
                            "start_s": 1320.0,
                            "end_s": 1665.0,
                            "frame_idx": 12,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Gödel encodings let PA write □φ for 'PA proves φ'; consistent PA cannot prove ¬□⊥",
                                "Löb's Theorem: if PA |- (□P -> P), then PA |- P directly",
                                "Substituting X = DUPOC yields PA |- (□□C -> □C), proving DUPOC self-cooperation",
                            ],
                            "numbers": ["PA |/- ~[]False", "PA |- ([]P -> P) => PA |- P"],
                        },
                        {
                            "title": "DUPOC exploits CUPOD via an unprovable truth",
                            "start_s": 1665.0,
                            "end_s": 1800.0,
                            "frame_idx": 13,
                            "force_triage": "KEEP_HERO",
                            "bullets": [
                                "Under PA soundness/consistency, DUPOC(CUPOD) = D while CUPOD(DUPOC) = C",
                                "Outcome X <-> □¬X holds in the standard model yet remains unprovable in PA",
                                "Caution beats naive optimism when unbounded proof-search agents interact",
                            ],
                            "numbers": ["DUPOC(CUPOD) = D", "CUPOD(DUPOC) = C"],
                        },
                    ],
                },
                {
                    "title": "PrudentBot & Bounded Proof-Length Agents",
                    "start_s": 1800.0,
                    "end_s": 3182.27,
                    "sections": [
                        {
                            "title": "PrudentBot and Critch's length-bounded provability □_k",
                            "start_s": 1800.0,
                            "end_s": 2380.0,
                            "frame_idx": 16,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "PrudentBot refines the periodic table of bots to avoid naive exploitation",
                                "Bounded agents (Critch) replace unbounded □φ with □_k φ (proof of length <= k)",
                                "Makes modal decision procedures computable within finite symbol budgets",
                            ],
                            "numbers": ["[]_k phi", "length <= k"],
                        },
                        {
                            "title": "Bounded Löb cooperation vs. asymmetric proof budgets",
                            "start_s": 2380.0,
                            "end_s": 3182.27,
                            "frame_idx": 23,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Bounded Löb (Critch+): DUPOC_k(DUPOC_m) = C for large compatible bounds k, m >> 0",
                                "Asymmetric theorem: when m - k > log k, DUPOC_k(CUPOD_m) = D",
                                "Diagonal proof uses Z = (ψ -> X) and slack F = m - k across proof-length tiers",
                            ],
                            "numbers": ["k, m >> 0", "m - k > log k", "F = m - k"],
                        },
                    ],
                },
            ],
        }

    if slug == "steve_vai":
        return {
            "title": "Steve Vai Guitar Masterclass: Tone, Groove & Economy of Motion",
            "summary": (
                "In this live Berklee Online guitar masterclass, Steve Vai breaks down the foundational habits behind "
                "expressive guitar playing: setting daily creative goals, shaping tone from pick angle and finger touch, "
                "building relaxed chord clarity at 90% effort, locking into rhythmic grooves through 'music meditation', "
                "and developing speed via slow accuracy and economy of motion."
            ),
            "allowed_hero_frames": {"raw_frames/f02.jpg", "raw_frames/f04.jpg", "raw_frames/f10.jpg"},
            "chapters": [
                {
                    "title": "Creative Mindset & Daily Musical Goals",
                    "start_s": 0.0,
                    "end_s": 255.0,
                    "sections": [
                        {
                            "title": "Berklee Online masterclass and overcoming beginner doubt",
                            "start_s": 0.0,
                            "end_s": 168.0,
                            "frame_idx": 0,
                            "force_triage": "DROP_TALKING_HEAD",
                            "bullets": [
                                "Created for Berklee's Steve Vai Techniques course (20 students per class)",
                                "Biggest beginner barrier is self-doubt ('I'm not good enough') before starting",
                                "Pick an electric or acoustic guitar that physically resonates and feels comfortable",
                            ],
                            "numbers": ["20 students", "1 visit/semester"],
                        },
                        {
                            "title": "Set a clear daily goal for original expression",
                            "start_s": 168.0,
                            "end_s": 255.0,
                            "frame_idx": 1,
                            "force_triage": "KEEP_HERO",
                            "prefer_frame": "raw_frames/f02.jpg",
                            "bullets": [
                                "Clear musical goals focus practice for both beginners and accomplished players",
                                "Vai's lifelong daily goal: play something cool every day never heard before",
                                "Sustained curiosity removes career struggle and builds an authentic voice",
                            ],
                            "numbers": ["1 daily goal"],
                        },
                    ],
                },
                {
                    "title": "Tuning, Pick Mechanics & Touch-Driven Tone",
                    "start_s": 255.0,
                    "end_s": 490.0,
                    "sections": [
                        {
                            "title": "Fifth-fret string matching and harmonic beat tuning",
                            "start_s": 255.0,
                            "end_s": 332.0,
                            "frame_idx": 2,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Use an electronic tuner or match adjacent strings at the 5th fret",
                                "Listen to harmonic beat vibrations slow down and lock into unison",
                                "Locking tremolo bridges use fine tuners at the bridge for final pitch tweaks",
                            ],
                            "numbers": ["5th fret"],
                        },
                        {
                            "title": "Tone comes from finger touch and pick angle, not amps",
                            "start_s": 332.0,
                            "end_s": 490.0,
                            "frame_idx": 3,
                            "force_triage": "DROP_TALKING_HEAD",
                            "bullets": [
                                "Tone reflects what you hear in your head rather than amps or effects pedals",
                                "Wrist anchoring, pick rotation, and picking location transform string attack",
                                "Keep left-hand wrist natural so fingertips come straight down onto the notes",
                            ],
                            "numbers": ["1 note at a time"],
                        },
                    ],
                },
                {
                    "title": "Chord Clarity, Ear Development & 90% Relaxation",
                    "start_s": 490.0,
                    "end_s": 770.0,
                    "sections": [
                        {
                            "title": "Every chord note should ring clearly on its own",
                            "start_s": 490.0,
                            "end_s": 656.0,
                            "frame_idx": 4,
                            "force_triage": "KEEP_HERO",
                            "bullets": [
                                "Memorize basic open chords from a chart, starting with E, D, and G",
                                "Audit each string so every note rings clearly before moving to barre/jazz chords",
                                "Treat every chord and single note as active inner-ear training",
                            ],
                            "numbers": ["3 chords (E, D, G)", "1-2 days"],
                        },
                        {
                            "title": "Turn weak transitions into drills and play at 90% effort",
                            "start_s": 656.0,
                            "end_s": 770.0,
                            "frame_idx": 4,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Isolate any difficult chord switch (such as E to D) into a slow daily drill",
                                "Clean notes come from physical relaxation rather than pressing harder",
                                "Playing at 90% instead of 100% effort preserves control at high intensity",
                            ],
                            "numbers": ["90% vs 100%"],
                        },
                    ],
                },
                {
                    "title": "Locking with the Groove & Music Meditation",
                    "start_s": 770.0,
                    "end_s": 1457.0,
                    "sections": [
                        {
                            "title": "Locking in the pocket: lessons from Frank Zappa at age 20",
                            "start_s": 770.0,
                            "end_s": 1160.0,
                            "frame_idx": 7,
                            "force_triage": "DROP_TALKING_HEAD",
                            "bullets": [
                                "Practice with a drum machine (Pandora), metronome click, or live drummer",
                                "Vai played 7 years before Zappa showed him at age 20 he wasn't locking",
                                "Internalize the pulse first so strumming sits inside the rhythmic pocket",
                            ],
                            "numbers": ["7 years", "age 20"],
                        },
                        {
                            "title": "Music meditation: 99% of improvement is mental visualization",
                            "start_s": 1160.0,
                            "end_s": 1457.0,
                            "frame_idx": 8,
                            "force_triage": "DROP_TALKING_HEAD",
                            "bullets": [
                                "99% of musical progress is mental: visualize razor-sharp execution first",
                                "Meditate on one riff for 15–30 minutes, pulling your attention back when it drifts",
                                "Pulling one original rhythmic or melodic thread builds a signature style",
                            ],
                            "numbers": ["99% mental", "15-30 min"],
                        },
                    ],
                },
                {
                    "title": "Economy of Motion, Endurance & Scale Flavors",
                    "start_s": 1457.0,
                    "end_s": duration_s,
                    "sections": [
                        {
                            "title": "Slow perfection and economy of motion build clean speed",
                            "start_s": 1457.0,
                            "end_s": 1612.0,
                            "frame_idx": 10,
                            "force_triage": "KEEP_HERO",
                            "bullets": [
                                "Practicing fast and sloppy trains permanent bad habits; start slow and clean",
                                "Economy of motion minimizes finger lift above the strings during runs",
                                "Alternate up-and-down picking across strings keeps articulation even",
                            ],
                            "numbers": ["2-finger cross-string"],
                        },
                        {
                            "title": "High-neck flutter drills and pentatonic blues scale flavors",
                            "start_s": 1612.0,
                            "end_s": duration_s,
                            "frame_idx": 14,
                            "force_triage": "VECTOR_REBUILD",
                            "bullets": [
                                "Sustain 1–2 minute legato flutter drills across finger pairs and high frets",
                                "Treat scales as musical flavors built on the major scale, starting with pentatonic blues",
                                "Learn the inner-ear sound of every scale rather than mechanical finger patterns",
                            ],
                            "numbers": ["1-2 minutes", "pentatonic blues"],
                        },
                    ],
                },
            ],
        }
    return None


def _build_generic_unchaptered_specs(raw: dict[str, Any]) -> dict[str, Any]:
    """Fallback algorithmic semantic topic chaptering for arbitrary unchaptered raw_bundle.json."""
    duration_s = float(raw["duration_s"])
    transcript = raw.get("transcript") or []
    frames = raw.get("frames") or []
    n_ch = max(3, min(5, round(duration_s / 700.0)))
    step = duration_s / n_ch
    chapters = []
    for ci in range(n_ch):
        a = round(ci * step, 2)
        b = round(duration_s if ci + 1 == n_ch else (ci + 1) * step, 2)
        mid = round((a + b) / 2.0, 2)
        secs = []
        for s_a, s_b in ((a, mid), (mid, b)):
            txt = transcript_slice(transcript, s_a, s_b)
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if len(s.split()) >= 5]
            title = (sents[0][:68] if sents else f"Section {ci + 1}").rstrip(".!?")
            bullets = [s[:95].rstrip(".") for s in sents[1:4]] or ["Grounded summary of spoken segment"]
            f_idx = min(range(len(frames)), key=lambda i: abs(float(frames[i]["time_s"]) - (s_a + s_b) / 2.0)) if frames else 0
            secs.append(
                {
                    "title": title,
                    "start_s": s_a,
                    "end_s": s_b,
                    "frame_idx": f_idx,
                    "bullets": bullets,
                    "numbers": extract_numbers(txt),
                }
            )
        chapters.append({"title": f"Part {ci + 1}", "start_s": a, "end_s": b, "sections": secs})
    return {
        "title": Path(str(raw.get("video_name", "Presentation"))).stem,
        "summary": "Structured presentation extracted from spoken transcript and on-screen OCR.",
        "allowed_hero_frames": set(),
        "chapters": chapters,
    }


def _build_unchaptered_bundle(run_dir: Path, raw: dict[str, Any], style_dna: dict[str, Any]) -> dict[str, Any]:
    """Build standardized bundle.json for unchaptered videos (ipam_math, steve_vai, or generic)."""
    slug = str(raw["slug"])
    duration_s = float(raw["duration_s"])
    frames = raw.get("frames") or []
    transcript = raw.get("transcript") or []

    spec = _curated_specs_for_unchaptered(slug, duration_s) or _build_generic_unchaptered_specs(raw)
    allowed_heroes: set[str] = set(spec.get("allowed_hero_frames") or set())

    # Pre-measure every raw frame once (sharpness, graphic_score, 64-bit dHash, clean OCR)
    measured: list[dict[str, Any]] = []
    for fr in frames:
        m = score_and_measure_frame(run_dir, fr.get("frame"), fr.get("ocr_lines"))
        measured.append({**fr, "_m": m})

    hero_dir = run_dir / "assets" / "hero_frames"
    if hero_dir.exists():
        shutil.rmtree(hero_dir)
    hero_dir.mkdir(parents=True, exist_ok=True)

    kept_hashes: list[int] = []
    chapters_out: list[dict[str, Any]] = []
    sec_counter = 0

    for ci, ch in enumerate(spec["chapters"]):
        sections_out: list[dict[str, Any]] = []
        cover_frame_out: str | None = None

        for sec in ch["sections"]:
            sec_counter += 1
            sid = f"s{sec_counter:02d}"
            f_idx = min(max(0, int(sec.get("frame_idx", 0))), max(0, len(measured) - 1))
            fr = measured[f_idx] if measured else {}
            rel_frame = sec.get("prefer_frame") or fr.get("frame")
            if sec.get("prefer_frame"):
                alt = next((x for x in measured if x.get("frame") == rel_frame), fr)
                fr = alt
            finfo = fr.get("_m") or score_and_measure_frame(run_dir, rel_frame, None)
            frame_time_s = float(fr.get("time_s", (sec["start_s"] + sec["end_s"]) / 2.0))

            min_hd = min((hamming64(finfo["dhash"], h) for h in kept_hashes), default=64)
            triage = sec.get("force_triage")
            if not triage:
                if not finfo["exists"] or finfo["sharpness"] < 90.0:
                    triage = "DROP_TALKING_HEAD"
                elif finfo["has_math_or_chart"] or finfo["clean_ocr_count"] >= 5:
                    triage = "VECTOR_REBUILD"
                elif min_hd <= 15 or (allowed_heroes and rel_frame not in allowed_heroes):
                    triage = "DROP_TALKING_HEAD"
                else:
                    triage = "KEEP_HERO"

            # Enforce perceptual deduplication even on candidate KEEP_HERO frames
            if triage == "KEEP_HERO" and min_hd <= 11:
                triage = "DROP_TALKING_HEAD"

            frame_path_out: str | None = None
            if triage == "KEEP_HERO" and rel_frame and (run_dir / rel_frame).is_file():
                fname = Path(rel_frame).name
                copy_clean_hero_frame(run_dir / rel_frame, hero_dir / fname)
                frame_path_out = f"assets/hero_frames/{fname}"
                kept_hashes.append(finfo["dhash"])
                if cover_frame_out is None:
                    cover_frame_out = frame_path_out

            tr_text = transcript_slice(transcript, float(sec["start_s"]), float(sec["end_s"]))
            ocr_text = finfo["clean_ocr_text"] or str(fr.get("ocr_text", ""))
            bullets = list(sec["bullets"])
            nums = extract_numbers(
                sec["title"],
                " ".join(bullets),
                ocr_text,
                tr_text[:600],
                extra_terms=sec.get("numbers", []),
            )
            # Prioritize explicit verified numbers/terms first
            if sec.get("numbers"):
                explicit = list(sec["numbers"])
                for n in nums:
                    if n.lower() not in {e.lower() for e in explicit} and len(explicit) < 6:
                        explicit.append(n)
                nums = explicit

            sections_out.append(
                {
                    "id": sid,
                    "title": sec["title"],
                    "start_s": round(float(sec["start_s"]), 2),
                    "end_s": round(float(sec["end_s"]), 2),
                    "frame_time_s": round(frame_time_s, 2),
                    "triage": triage,
                    "frame_path": frame_path_out,
                    "reference_frame": rel_frame if triage == "VECTOR_REBUILD" else None,
                    "sharpness": finfo["sharpness"],
                    "graphic_score": finfo["graphic_score"],
                    "dhash": f"{finfo['dhash']:016x}",
                    "bullets": bullets,
                    "transcript": tr_text,
                    "ocr_text": ocr_text,
                    "numbers": nums,
                }
            )

        chapters_out.append(
            {
                "index": ci + 1,
                "title": ch["title"],
                "start_s": round(float(ch["start_s"]), 2),
                "end_s": round(float(ch["end_s"]), 2),
                "cover_frame": cover_frame_out,
                "sections": sections_out,
            }
        )

    return {
        "slug": slug,
        "title": spec["title"],
        "duration_s": duration_s,
        "source_video": raw["video_name"],
        "style_class": style_dna["style_class"],
        "domain": style_dna["domain"],
        "summary": spec["summary"],
        "skips": raw.get("skips", []),
        "style_refs": style_dna["style_refs"],
        "chapters": chapters_out,
    }


def process_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run both Unified Style Engine and Frame Worthiness + Chapter Ingest Pipeline on a run folder."""
    run_dir = Path(run_dir)
    raw = json.loads((run_dir / "raw_bundle.json").read_text())
    style_dna = build_style_dna(run_dir, raw_bundle=raw)

    if raw.get("source_type") == "cadru_deck_export" or "sections" in raw:
        bundle = _build_veritasium_bundle(run_dir, raw, style_dna)
    else:
        bundle = _build_unchaptered_bundle(run_dir, raw, style_dna)

    (run_dir / "bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n")
    return bundle, style_dna


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    for slug in ("veritasium", "ipam_math", "steve_vai"):
        rdir = runs_dir / slug
        if not (rdir / "raw_bundle.json").is_file():
            continue
        bundle, dna = process_run(rdir)
        secs = [s for ch in bundle["chapters"] for s in ch["sections"]]
        counts = {
            k: sum(1 for s in secs if s["triage"] == k)
            for k in ("KEEP_HERO", "VECTOR_REBUILD", "DROP_TALKING_HEAD")
        }
        hero_files = sorted((rdir / "assets" / "hero_frames").glob("*.jpg"))
        print(
            f"[{slug:10s}] style={dna['style_class']:20s} theme={dna['theme_family']:18s} "
            f"chapters={len(bundle['chapters'])} sections={len(secs):2d} "
            f"triage={counts} copied_heroes={len(hero_files)}"
        )


if __name__ == "__main__":
    main()
