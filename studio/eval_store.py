"""Persistent atomic Eval Store for benchmark videos, immutable snapshots, and Elo matches.

Stores all evaluation state under `runs/_eval/`:
  - `benchmark.json`: tracked benchmark videos and dismissed auto-discovery slugs
  - `snapshots/<snapshot_id>/meta.json` + immutable copied artifact previews
  - `matches.json`: LLM pairwise Arena matches
  - `human_votes.json`: human pairwise calibration votes
  - `blind_pairs.json`: pending/resolved blind pair tokens (so UI never leaks version tags)

All writes use a `threading.RLock()` and atomic `tmp -> os.replace` writes.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shutil
import threading
from typing import Any
import uuid

from studio.eval_elo import (
    compute_bradley_terry_ratings,
    compute_human_judge_agreement,
)

VERTICALS: tuple[str, ...] = ("deck", "infographic", "charts")

RECOMMENDED_GENRE_SLOTS: list[dict[str, str]] = [
    {
        "id": "vector_science_bio",
        "label": "3Blue1Brown / Kurzgesagt — Vector Science & Biology",
        "tier": "Tier 1 · Vector Science",
        "keywords": "3blue1brown,kurzgesagt,vector science,biology,animation",
    },
    {
        "id": "tennis_tactical",
        "label": "Tennis Tactical Breakdown — Racket Sports Analytics",
        "tier": "Tier 2 · Racket Sports Analytics",
        "keywords": "tennis,racket,sports analytics",
    },
    {
        "id": "product_keynote",
        "label": "Product Launch / Sales Keynote — Apple / Stripe / NVIDIA",
        "tier": "Tier 1 · Product Keynote",
        "keywords": "product launch,sales keynote,keynote,apple,stripe,nvidia",
    },
    {
        "id": "webinar_finance",
        "label": "Webinar / All-Hands / Earnings — Business & Finance Tables",
        "tier": "Tier 2 · Business & Finance",
        "keywords": "webinar,all-hands,earnings,finance,business",
    },
    {
        "id": "podcast_standup",
        "label": "Podcast / Standup — Pure Talking Head T0 Stress Test",
        "tier": "Tier 3 · Talking Head T0",
        "keywords": "podcast,standup,talking head,t0",
    },
]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_id_part(text: str, max_len: int = 24, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text or "").strip()).strip("_-")
    if max_len > 0:
        cleaned = cleaned[:max_len].strip("_-")
    return cleaned or fallback


def _is_safe_name(name: str) -> bool:
    if not name or not isinstance(name, str):
        return False
    if name in (".", "..") or "/" in name or "\\" in name or ".." in name:
        return False
    return True


def _clean_video_title(raw: str, fallback_slug: str) -> str:
    title = str(raw or "").strip()
    if title:
        title = re.sub(r"\.(mp4|mov|mkv|webm|m4v)$", "", title, flags=re.IGNORECASE).strip()
        if title:
            return title
    return fallback_slug.replace("_", " ").strip() or fallback_slug


def _infer_genre_and_tier(slug: str, title: str, explicit_genre: str | None = None) -> tuple[str, str]:
    s_low = slug.lower()
    t_low = title.lower()
    if explicit_genre and explicit_genre != "General":
        g = explicit_genre
    elif "relativity" in s_low or "veritasium" in t_low:
        return "Science Explainer", "Tier 1 · Science Explainer"
    elif "tsimerman" in s_low or "tsimerman" in t_low or "game theory" in t_low:
        return "Chalkboard Math / Game Theory", "Tier 2 · Chalkboard Math / Game Theory"
    elif "f1" in s_low or "nurburgring" in s_low or "grand prix" in t_low:
        return "Sports Broadcast", "Tier 2 · Sports Broadcast"
    else:
        g = explicit_genre or "General"

    g_low = g.lower()
    for slot in RECOMMENDED_GENRE_SLOTS:
        if g_low == slot["label"].lower() or any(
            kw.strip() in g_low for kw in slot["keywords"].split(",")
        ):
            return g, slot["tier"]
    if g == "Science Explainer":
        return g, "Tier 1 · Science Explainer"
    if g == "Chalkboard Math / Game Theory":
        return g, "Tier 2 · Chalkboard Math / Game Theory"
    if g == "Sports Broadcast":
        return g, "Tier 2 · Sports Broadcast"
    if g == "General":
        return "General", "Custom"
    return g, f"Custom · {g}"


def _slot_is_covered(slot: dict[str, str], videos: list[dict[str, Any]]) -> bool:
    label_low = slot["label"].lower()
    keywords = [kw.strip().lower() for kw in slot["keywords"].split(",") if kw.strip()]
    for v in videos:
        hay = f"{v.get('genre', '')} {v.get('tier', '')}".lower()
        if label_low in hay or any(kw in hay for kw in keywords):
            return True
    return False


def _read_session_summary(session_path: Path, slug: str) -> dict[str, Any]:
    try:
        data = json.loads(session_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"title": _clean_video_title("", slug), "duration_s": 0.0, "source_type": "session", "source_ref": ""}

    video_meta = data.get("video") if isinstance(data.get("video"), dict) else {}
    raw_title = (
        data.get("title")
        or data.get("video_title")
        or video_meta.get("title")
        or video_meta.get("name")
        or ""
    )
    title = _clean_video_title(raw_title, slug)
    duration_s = float(data.get("duration_s") or video_meta.get("duration_s") or 0.0)
    source_url = str(data.get("source_url") or data.get("url") or "").strip()
    source_type = str(
        data.get("source_type")
        or ("youtube" if source_url else "session")
    )
    source_ref = str(
        data.get("source_ref")
        or source_url
        or video_meta.get("name")
        or ""
    )
    return {
        "title": title,
        "duration_s": round(duration_s, 2),
        "source_type": source_type,
        "source_ref": source_ref,
        "genre": str(data.get("genre") or "").strip() or None,
    }


def _extract_preview_urls_list(visuals: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(visuals, dict):
        p = visuals.get("preview_urls")
        if isinstance(p, list):
            for u in p:
                if isinstance(u, str) and u.strip():
                    urls.append(u.strip())
                elif isinstance(u, dict) and isinstance(u.get("url"), str):
                    urls.append(u["url"].strip())
        elif isinstance(p, dict):
            for val in p.values():
                if isinstance(val, str) and val.strip():
                    urls.append(val.strip())
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, str) and item.strip():
                            urls.append(item.strip())
    return urls


class EvalStore:
    """Thread-safe, atomic JSON persistence for benchmark videos, snapshots, and Arena Elo."""

    def __init__(self, runs_dir: Path | str) -> None:
        self.runs_dir = Path(runs_dir).resolve()
        self.eval_dir = self.runs_dir / "_eval"
        self.snapshots_dir = self.eval_dir / "snapshots"
        self.benchmark_path = self.eval_dir / "benchmark.json"
        self.matches_path = self.eval_dir / "matches.json"
        self.human_votes_path = self.eval_dir / "human_votes.json"
        self.blind_pairs_path = self.eval_dir / "blind_pairs.json"
        self._lock = threading.RLock()
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    def _read_json(self, path: Path, default: Any) -> Any:
        with self._lock:
            if not path.is_file():
                return copy.deepcopy(default)
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return copy.deepcopy(default)

    def _write_json(self, path: Path, data: Any) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                payload = json.dumps(data, indent=2, ensure_ascii=False)
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def _load_benchmark_doc(self) -> dict[str, Any]:
        doc = self._read_json(self.benchmark_path, {"videos": {}, "removed_slugs": []})
        if not isinstance(doc, dict):
            doc = {"videos": {}, "removed_slugs": []}
        if not isinstance(doc.get("videos"), dict):
            doc["videos"] = {}
        if not isinstance(doc.get("removed_slugs"), list):
            doc["removed_slugs"] = []
        return doc

    def _detect_run_artifacts(self, run_dir: Path) -> dict[str, bool]:
        if not run_dir.is_dir():
            return {"deck": False, "infographic": False, "charts": False}
        slides_dir = run_dir / "slides_png"
        has_deck = (
            (slides_dir.is_dir() and any(slides_dir.glob("slide_*.png")))
            or (run_dir / "deck.html").is_file()
        )
        info_dir = run_dir / "infographic"
        has_infographic = (
            (info_dir / "infographic.png").is_file()
            or (info_dir / "infographic.html").is_file()
        )
        charts_dir = run_dir / "charts"
        has_charts = (
            (charts_dir / "charts_manifest.json").is_file()
            or (charts_dir.is_dir() and any(charts_dir.glob("chart_*_2x.png")))
        )
        return {
            "deck": bool(has_deck),
            "infographic": bool(has_infographic),
            "charts": bool(has_charts),
        }

    def list_benchmark(self) -> dict[str, Any]:
        """Auto-discover sessions under `runs/*/session/session.json` and return benchmark state."""
        with self._lock:
            doc = self._load_benchmark_doc()
            videos_map: dict[str, dict[str, Any]] = doc["videos"]
            removed = set(str(s) for s in doc.get("removed_slugs", []))
            dirty = False

            if self.runs_dir.is_dir():
                for child in sorted(self.runs_dir.iterdir(), key=lambda p: p.name):
                    if not child.is_dir():
                        continue
                    slug = child.name
                    if slug.startswith("_") or slug.startswith(".") or slug in removed:
                        continue
                    session_json = child / "session" / "session.json"
                    if not session_json.is_file():
                        continue
                    if slug not in videos_map:
                        summary = _read_session_summary(session_json, slug)
                        genre, tier = _infer_genre_and_tier(
                            slug, summary["title"], summary.get("genre")
                        )
                        videos_map[slug] = {
                            "slug": slug,
                            "title": summary["title"],
                            "genre": genre,
                            "tier": tier,
                            "duration_s": summary["duration_s"],
                            "source_type": summary["source_type"],
                            "source_ref": summary["source_ref"],
                            "added_at": _now_iso(),
                        }
                        dirty = True

            if dirty:
                doc["videos"] = videos_map
                self._write_json(self.benchmark_path, doc)

            all_snaps = self.list_snapshots()
            snaps_by_slug: dict[str, list[dict[str, Any]]] = {}
            for snap in all_snaps:
                snaps_by_slug.setdefault(snap["slug"], []).append(snap)

            video_rows: list[dict[str, Any]] = []
            with_session_cnt = 0
            evaluated_cnt = 0

            for slug, entry in videos_map.items():
                if not _is_safe_name(slug):
                    continue
                run_dir = self.runs_dir / slug
                session_json = run_dir / "session" / "session.json"
                has_session = session_json.is_file()
                if has_session:
                    with_session_cnt += 1

                title = str(entry.get("title") or "").strip()
                duration_s = float(entry.get("duration_s") or 0.0)
                if has_session and (not title or duration_s <= 0.0):
                    summary = _read_session_summary(session_json, slug)
                    if not title:
                        title = summary["title"]
                    if duration_s <= 0.0:
                        duration_s = summary["duration_s"]
                if not title:
                    title = _clean_video_title("", slug)

                genre = str(entry.get("genre") or "General")
                tier = str(entry.get("tier") or "")
                if not tier:
                    genre, tier = _infer_genre_and_tier(slug, title, genre)

                slug_snaps = snaps_by_slug.get(slug, [])
                snapshot_count = len(slug_snaps)
                if snapshot_count > 0:
                    evaluated_cnt += 1
                latest_snap = slug_snaps[0] if slug_snaps else None

                latest_scores: dict[str, Any] = {v: None for v in VERTICALS}
                if latest_snap:
                    snap_scores = latest_snap.get("scores") or {}
                    for v in VERTICALS:
                        if v in snap_scores and snap_scores[v] is not None:
                            latest_scores[v] = snap_scores[v]

                video_rows.append(
                    {
                        "slug": slug,
                        "title": title,
                        "genre": genre,
                        "tier": tier,
                        "duration_s": round(duration_s, 2),
                        "source_type": str(entry.get("source_type") or "session"),
                        "source_ref": str(entry.get("source_ref") or ""),
                        "has_session": has_session,
                        "artifacts": self._detect_run_artifacts(run_dir),
                        "latest_snapshot_id": latest_snap["snapshot_id"] if latest_snap else None,
                        "latest_run_id": latest_snap.get("run_id") if latest_snap else None,
                        "latest_version_tag": latest_snap["version_tag"] if latest_snap else None,
                        "latest_scores": latest_scores,
                        "snapshot_count": snapshot_count,
                    }
                )

            def _tier_sort_key(row: dict[str, Any]) -> tuple[int, str]:
                t = row.get("tier", "")
                if t.startswith("Tier 1"):
                    return (1, row["title"].lower())
                if t.startswith("Tier 2"):
                    return (2, row["title"].lower())
                if t.startswith("Tier 3"):
                    return (3, row["title"].lower())
                return (4, row["title"].lower())

            video_rows.sort(key=_tier_sort_key)
            missing_slots = [
                copy.deepcopy(slot)
                for slot in RECOMMENDED_GENRE_SLOTS
                if not _slot_is_covered(slot, video_rows)
            ]

            return {
                "videos": video_rows,
                "missing_genre_slots": missing_slots,
                "counts": {
                    "total": len(video_rows),
                    "with_session": with_session_cnt,
                    "evaluated": evaluated_cnt,
                },
            }

    def upsert_benchmark_video(
        self,
        slug: str,
        *,
        title: str,
        genre: str = "General",
        source_type: str = "session",
        source_ref: str = "",
        tier: str | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Insert or update a benchmark video entry in `benchmark.json`."""
        if not _is_safe_name(slug):
            raise ValueError(f"Invalid benchmark slug: {slug!r}")

        with self._lock:
            doc = self._load_benchmark_doc()
            videos_map = doc["videos"]
            removed = [s for s in doc.get("removed_slugs", []) if s != slug]
            doc["removed_slugs"] = removed

            existing = videos_map.get(slug, {})
            clean_title = _clean_video_title(title or existing.get("title", ""), slug)
            resolved_genre, resolved_tier = _infer_genre_and_tier(
                slug, clean_title, genre or existing.get("genre") or "General"
            )
            if tier:
                resolved_tier = tier

            resolved_dur = duration_s
            if resolved_dur is None:
                session_json = self.runs_dir / slug / "session" / "session.json"
                if session_json.is_file():
                    resolved_dur = _read_session_summary(session_json, slug)["duration_s"]
                else:
                    resolved_dur = float(existing.get("duration_s") or 0.0)

            record = {
                "slug": slug,
                "title": clean_title,
                "genre": resolved_genre,
                "tier": resolved_tier,
                "duration_s": round(float(resolved_dur), 2),
                "source_type": str(source_type or existing.get("source_type") or "session"),
                "source_ref": str(source_ref if source_ref != "" else existing.get("source_ref") or ""),
                "added_at": existing.get("added_at") or _now_iso(),
                "updated_at": _now_iso(),
            }
            videos_map[slug] = record
            doc["videos"] = videos_map
            self._write_json(self.benchmark_path, doc)
            return copy.deepcopy(record)

    def remove_benchmark_video(self, slug: str) -> bool:
        """Remove a video from `benchmark.json` and mark it dismissed from auto-discovery."""
        if not _is_safe_name(slug):
            return False
        with self._lock:
            doc = self._load_benchmark_doc()
            videos_map = doc["videos"]
            existed = slug in videos_map
            if existed:
                del videos_map[slug]
            removed = list(doc.get("removed_slugs", []))
            if slug not in removed:
                removed.append(slug)
            doc["videos"] = videos_map
            doc["removed_slugs"] = removed
            self._write_json(self.benchmark_path, doc)
            return existed

    def _snapshot_url(self, snapshot_id: str, rel_path: str) -> str:
        rel_clean = rel_path.lstrip("/")
        return f"/runs/_eval/snapshots/{snapshot_id}/{rel_clean}"

    def _copy_if_exists(self, src: Path, dst: Path) -> bool:
        if not src.is_file():
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        return True

    def _localize_eval_value(
        self,
        val: Any,
        *,
        snapshot_id: str,
        snap_dir: Path,
        vertical: str,
    ) -> Any:
        """Recursively copy referenced local image paths/URLs into `snap_dir` and rewrite URLs."""
        if isinstance(val, Path):
            val = str(val)

        if isinstance(val, str):
            s = val.strip()
            if not s:
                return val
            prefix = f"/runs/_eval/snapshots/{snapshot_id}/"
            if s.startswith(prefix):
                return s

            src_path: Path | None = None
            if s.startswith("/runs/"):
                rel = s[len("/runs/") :].split("?", 1)[0].lstrip("/")
                candidate = (self.runs_dir / rel).resolve()
                try:
                    candidate.relative_to(self.runs_dir)
                except ValueError:
                    candidate = None  # type: ignore[assignment]
                if candidate is not None and candidate.is_file():
                    src_path = candidate
            else:
                p = Path(s)
                if p.suffix.lower() in _IMAGE_EXTS:
                    try:
                        resolved = p.resolve()
                        if resolved.is_file():
                            src_path = resolved
                    except OSError:
                        src_path = None

            if src_path is None:
                return val

            if src_path.name == "style_ref_sheet.jpg":
                rel_dst = "session/style_ref_sheet.jpg"
            elif src_path.name == "diagram_refs_sheet.jpg":
                rel_dst = "session/diagram_refs_sheet.jpg"
            elif src_path.parent.name == "slides_png" and src_path.name.startswith("slide_"):
                rel_dst = f"slides_png/{src_path.name}"
            elif src_path.name == "infographic.png":
                rel_dst = "infographic/infographic.png"
            elif src_path.parent.name == "charts" and src_path.name.endswith("_2x.png"):
                rel_dst = f"charts/{src_path.name}"
            else:
                safe_name = _safe_id_part(src_path.stem, max_len=48, fallback="img") + src_path.suffix.lower()
                rel_dst = f"eval_visuals/{vertical}/{safe_name}"

            self._copy_if_exists(src_path, snap_dir / rel_dst)
            return self._snapshot_url(snapshot_id, rel_dst)

        if isinstance(val, list):
            return [
                self._localize_eval_value(
                    item, snapshot_id=snapshot_id, snap_dir=snap_dir, vertical=vertical
                )
                for item in val
            ]

        if isinstance(val, dict):
            return {
                k: self._localize_eval_value(
                    v, snapshot_id=snapshot_id, snap_dir=snap_dir, vertical=vertical
                )
                for k, v in val.items()
            }

        return val

    def create_snapshot(
        self,
        slug: str,
        version_tag: str,
        run_dir: Path | str,
        eval_results: dict[str, Any],
        *,
        timings: dict[str, float] | None = None,
        judge_mode: str = "auto_panel",
        run_mode: str = "eval_only",
        run_id: str | None = None,
        e2e_run_dir: str | None = None,
    ) -> dict[str, Any]:
        """Copy immutable artifact previews & eval visuals into a versioned snapshot."""
        if not _is_safe_name(slug):
            raise ValueError(f"Invalid snapshot slug: {slug!r}")

        run_path = Path(run_dir).resolve()
        ts_compact = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        # Keep snapshot_id opaque so blind-arena image URLs never leak version_tag or slug.
        snapshot_id = f"{ts_compact}_{uuid.uuid4().hex[:12]}"

        snap_dir = self.snapshots_dir / snapshot_id
        snap_dir.mkdir(parents=True, exist_ok=True)

        # Copy immutable baseline artifact previews strictly matching latest run manifests (no stale orphans).
        deck_urls: list[str] = []
        slides_src = run_path / "slides_png"
        if slides_src.is_dir():
            active_slides: list[Path] = []
            dk_st = run_path / "deck_v6_state.json"
            if dk_st.is_file():
                try:
                    _d = json.loads(dk_st.read_text(encoding="utf-8"))
                    _sm = _d.get("slides_meta") or _d.get("slides") or []
                    for idx_s, it_s in enumerate(_sm, start=1):
                        sn = int(it_s.get("slide_num") or idx_s) if isinstance(it_s, dict) else idx_s
                        cand = slides_src / f"slide_{sn:02d}.png"
                        if cand.is_file():
                            active_slides.append(cand)
                except Exception:
                    active_slides = []
            if not active_slides:
                active_slides = sorted(slides_src.glob("slide_*.png"))
            for png in active_slides:
                rel = f"slides_png/{png.name}"
                if self._copy_if_exists(png, snap_dir / rel):
                    deck_urls.append(self._snapshot_url(snapshot_id, rel))

        infographic_urls: list[str] = []
        info_png = run_path / "infographic" / "infographic.png"
        if self._copy_if_exists(info_png, snap_dir / "infographic" / "infographic.png"):
            infographic_urls.append(self._snapshot_url(snapshot_id, "infographic/infographic.png"))

        chart_urls: list[str] = []
        charts_src = run_path / "charts"
        if charts_src.is_dir():
            active_charts: list[Path] = []
            cm_src = charts_src / "charts_manifest.json"
            if cm_src.is_file():
                try:
                    _cm = json.loads(cm_src.read_text(encoding="utf-8"))
                    for idx_c, ch_m in enumerate(_cm.get("charts") or [], start=1):
                        if not isinstance(ch_m, dict):
                            continue
                        cid = str(ch_m.get("chart_id") or ch_m.get("id") or f"chart_{idx_c:02d}").strip()
                        cand = charts_src / f"{cid}_2x.png"
                        if cand.is_file():
                            active_charts.append(cand)
                except Exception:
                    active_charts = []
            if not active_charts:
                active_charts = sorted(charts_src.glob("chart_*_2x.png"))
            for png in active_charts:
                rel = f"charts/{png.name}"
                if self._copy_if_exists(png, snap_dir / rel):
                    chart_urls.append(self._snapshot_url(snapshot_id, rel))
            self._copy_if_exists(
                charts_src / "charts_manifest.json",
                snap_dir / "charts" / "charts_manifest.json",
            )

        session_src = (
            run_path / "session"
            if (run_path / "session").is_dir()
            else (self.runs_dir / slug / "session")
        )
        style_ref_url: str | None = None
        if self._copy_if_exists(
            session_src / "style_ref_sheet.jpg",
            snap_dir / "session" / "style_ref_sheet.jpg",
        ):
            style_ref_url = self._snapshot_url(snapshot_id, "session/style_ref_sheet.jpg")

        diagram_refs_url: str | None = None
        if self._copy_if_exists(
            session_src / "diagram_refs_sheet.jpg",
            snap_dir / "session" / "diagram_refs_sheet.jpg",
        ):
            diagram_refs_url = self._snapshot_url(snapshot_id, "session/diagram_refs_sheet.jpg")

        artifact_urls_by_vertical: dict[str, list[str]] = {
            "deck": deck_urls,
            "infographic": infographic_urls,
            "charts": chart_urls,
        }

        # Normalize & localize eval_results.
        raw_results = copy.deepcopy(eval_results or {})
        if isinstance(raw_results.get("verticals"), dict) and not any(
            v in raw_results for v in VERTICALS
        ):
            raw_results = copy.deepcopy(raw_results["verticals"])

        localized_results: dict[str, Any] = {}
        scores: dict[str, dict[str, float | None]] = {}
        content_vals: list[float] = []
        visual_vals: list[float] = []
        overall_vals: list[float] = []

        for v_name, v_payload in raw_results.items():
            if not isinstance(v_payload, dict):
                continue
            v_copy = copy.deepcopy(v_payload)
            if "visuals" in v_copy:
                v_copy["visuals"] = self._localize_eval_value(
                    v_copy["visuals"],
                    snapshot_id=snapshot_id,
                    snap_dir=snap_dir,
                    vertical=v_name,
                )
            else:
                v_copy["visuals"] = {}

            if isinstance(v_copy["visuals"], dict):
                existing_previews = _extract_preview_urls_list(v_copy["visuals"])
                if not existing_previews:
                    v_copy["visuals"]["preview_urls"] = list(
                        artifact_urls_by_vertical.get(v_name, [])
                    )
                if style_ref_url and not v_copy["visuals"].get("style_ref_url"):
                    v_copy["visuals"]["style_ref_url"] = style_ref_url
                if diagram_refs_url and not v_copy["visuals"].get("diagram_refs_url"):
                    v_copy["visuals"]["diagram_refs_url"] = diagram_refs_url
                if not v_copy["visuals"].get("judge_image_urls") and isinstance(
                    v_copy["visuals"].get("images"), list
                ):
                    v_copy["visuals"]["judge_image_urls"] = [
                        u
                        for u in v_copy["visuals"]["images"]
                        if isinstance(u, str) and u.startswith("/runs/")
                    ]

            localized_results[v_name] = v_copy

            if v_copy.get("ok") is False or v_copy.get("artifact_available") is False:
                scores[v_name] = {
                    "content_score": None,
                    "visual_score": None,
                    "overall_score": None,
                }
                continue

            c_score = v_copy.get("content_score")
            vis_score = v_copy.get("visual_score")
            ov_score = v_copy.get("overall_score")
            if ov_score is None and c_score is not None and vis_score is not None:
                ov_score = round(0.5 * float(c_score) + 0.5 * float(vis_score), 1)
            scores[v_name] = {
                "content_score": round(float(c_score), 1) if c_score is not None else None,
                "visual_score": round(float(vis_score), 1) if vis_score is not None else None,
                "overall_score": round(float(ov_score), 1) if ov_score is not None else None,
            }
            if c_score is not None:
                content_vals.append(float(c_score))
            if vis_score is not None:
                visual_vals.append(float(vis_score))
            if ov_score is not None:
                overall_vals.append(float(ov_score))

        # Also check if any eval_visuals were written inside snap_dir/eval_visuals/<v>/
        eval_visual_urls: dict[str, list[str]] = {}
        eval_vis_root = snap_dir / "eval_visuals"
        if eval_vis_root.is_dir():
            for v_dir in sorted(eval_vis_root.iterdir()):
                if v_dir.is_dir():
                    eval_visual_urls[v_dir.name] = [
                        self._snapshot_url(snapshot_id, f"eval_visuals/{v_dir.name}/{f.name}")
                        for f in sorted(v_dir.iterdir())
                        if f.is_file()
                    ]

        # Resolve video title from benchmark or session.
        video_title = _clean_video_title("", slug)
        session_json = session_src / "session.json"
        if session_json.is_file():
            video_title = _read_session_summary(session_json, slug)["title"]

        meta: dict[str, Any] = {
            "snapshot_id": snapshot_id,
            "run_id": str(run_id or "").strip() or None,
            "e2e_run_dir": str(e2e_run_dir or "").strip() or None,
            "slug": slug,
            "video_title": video_title,
            "version_tag": str(version_tag or "untagged").strip(),
            "created_at": _now_iso(),
            "judge_mode": judge_mode,
            "run_mode": run_mode,
            "timings": dict(timings or {}),
            "evaluated_verticals": list(localized_results.keys()),
            "scores": scores,
            "content_score": round(sum(content_vals) / len(content_vals), 1) if content_vals else None,
            "visual_score": round(sum(visual_vals) / len(visual_vals), 1) if visual_vals else None,
            "overall_score": round(sum(overall_vals) / len(overall_vals), 1) if overall_vals else None,
            "style_ref_url": style_ref_url,
            "diagram_refs_url": diagram_refs_url,
            "artifact_urls": artifact_urls_by_vertical,
            "eval_visual_urls": eval_visual_urls,
            "eval_results": localized_results,
        }

        self._write_json(snap_dir / "meta.json", meta)

        # Ensure benchmark entry exists for this slug without erasing user metadata.
        with self._lock:
            doc = self._load_benchmark_doc()
            if slug not in doc["videos"] and slug not in set(doc.get("removed_slugs", [])):
                genre, tier = _infer_genre_and_tier(slug, video_title)
                doc["videos"][slug] = {
                    "slug": slug,
                    "title": video_title,
                    "genre": genre,
                    "tier": tier,
                    "duration_s": _read_session_summary(session_json, slug)["duration_s"]
                    if session_json.is_file()
                    else 0.0,
                    "source_type": "session",
                    "source_ref": "",
                    "added_at": _now_iso(),
                }
                self._write_json(self.benchmark_path, doc)

        return copy.deepcopy(meta)

    def get_snapshot_dir(self, snapshot_id: str) -> Path | None:
        if not _is_safe_name(snapshot_id):
            return None
        snap_dir = self.snapshots_dir / snapshot_id
        if snap_dir.is_dir() and (snap_dir / "meta.json").is_file():
            return snap_dir
        return None

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        snap_dir = self.get_snapshot_dir(snapshot_id)
        if snap_dir is None:
            return None
        data = self._read_json(snap_dir / "meta.json", None)
        return data if isinstance(data, dict) else None

    def list_snapshots(
        self,
        slug: str | None = None,
        version_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return snapshots newest-first, optionally filtered by `slug` and/or `version_tag`."""
        with self._lock:
            if not self.snapshots_dir.is_dir():
                return []
            items: list[dict[str, Any]] = []
            for d in self.snapshots_dir.iterdir():
                if not d.is_dir():
                    continue
                meta_path = d / "meta.json"
                if not meta_path.is_file():
                    continue
                meta = self._read_json(meta_path, None)
                if not isinstance(meta, dict):
                    continue
                if slug is not None and meta.get("slug") != slug:
                    continue
                if version_tag is not None and meta.get("version_tag") != version_tag:
                    continue
                items.append(meta)

            items.sort(
                key=lambda s: (str(s.get("created_at") or ""), str(s.get("snapshot_id") or "")),
                reverse=True,
            )
            return items

    def _enrich_match_record(self, rec: dict[str, Any], *, is_human: bool) -> dict[str, Any]:
        out = copy.deepcopy(rec)
        sa = str(out.get("snapshot_a") or out.get("snapshot_a_id") or "").strip()
        sb = str(out.get("snapshot_b") or out.get("snapshot_b_id") or "").strip()
        if sa:
            out["snapshot_a"] = sa
        if sb:
            out["snapshot_b"] = sb

        snap_a = self.get_snapshot(sa) if sa else None
        snap_b = self.get_snapshot(sb) if sb else None
        if snap_a and not out.get("version_a"):
            out["version_a"] = snap_a.get("version_tag")
        if snap_b and not out.get("version_b"):
            out["version_b"] = snap_b.get("version_tag")
        if not out.get("slug") and snap_a:
            out["slug"] = snap_a.get("slug")
        if not out.get("created_at"):
            out["created_at"] = _now_iso()
        id_key = "vote_id" if is_human else "match_id"
        if not out.get(id_key):
            out[id_key] = f"{'hv' if is_human else 'lm'}_{uuid.uuid4().hex[:10]}"
        return out

    def record_match(self, match: dict[str, Any]) -> dict[str, Any]:
        """Persist an LLM pairwise Arena match atomically to `matches.json`."""
        with self._lock:
            rows = self._read_json(self.matches_path, [])
            if not isinstance(rows, list):
                rows = []
            record = self._enrich_match_record(match, is_human=False)
            rows.append(record)
            self._write_json(self.matches_path, rows)
            return copy.deepcopy(record)

    def list_matches(self, vertical: str | None = None) -> list[dict[str, Any]]:
        """List LLM Arena matches (newest first), optionally filtered by vertical."""
        rows = self._read_json(self.matches_path, [])
        if not isinstance(rows, list):
            return []
        v_filter = vertical.strip().lower() if vertical and vertical.strip().lower() != "all" else None
        out = [
            r
            for r in rows
            if isinstance(r, dict) and (v_filter is None or str(r.get("vertical") or "").lower() == v_filter)
        ]
        out.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return out

    def record_human_vote(self, vote: dict[str, Any]) -> dict[str, Any]:
        """Persist a human calibration vote atomically to `human_votes.json`."""
        with self._lock:
            rows = self._read_json(self.human_votes_path, [])
            if not isinstance(rows, list):
                rows = []
            record = self._enrich_match_record(vote, is_human=True)
            rows.append(record)
            self._write_json(self.human_votes_path, rows)
            return copy.deepcopy(record)

    def list_human_votes(self, vertical: str | None = None) -> list[dict[str, Any]]:
        """List human calibration votes (newest first), optionally filtered by vertical."""
        rows = self._read_json(self.human_votes_path, [])
        if not isinstance(rows, list):
            return []
        v_filter = vertical.strip().lower() if vertical and vertical.strip().lower() != "all" else None
        out = [
            r
            for r in rows
            if isinstance(r, dict) and (v_filter is None or str(r.get("vertical") or "").lower() == v_filter)
        ]
        out.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return out

    def _matches_to_bt_inputs(
        self,
        records: list[dict[str, Any]],
        snap_tag_map: dict[str, str],
    ) -> list[dict[str, Any]]:
        bt_inputs: list[dict[str, Any]] = []
        for rec in records:
            sa = str(rec.get("snapshot_a") or rec.get("snapshot_a_id") or "").strip()
            sb = str(rec.get("snapshot_b") or rec.get("snapshot_b_id") or "").strip()
            tag_a = str(rec.get("version_a") or snap_tag_map.get(sa) or rec.get("player_a") or sa).strip()
            tag_b = str(rec.get("version_b") or snap_tag_map.get(sb) or rec.get("player_b") or sb).strip()
            winner = rec.get("winner")
            if not tag_a or not tag_b or tag_a == tag_b or not winner:
                continue
            bt_inputs.append({"player_a": tag_a, "player_b": tag_b, "winner": winner})
        return bt_inputs

    def get_leaderboard(self) -> dict[str, Any]:
        """Compute Bradley-Terry Elo leaderboards (LLM & human) per vertical + agreement."""
        snapshots = self.list_snapshots()
        snap_tag_map = {
            s["snapshot_id"]: str(s.get("version_tag") or "").strip()
            for s in snapshots
            if s.get("snapshot_id")
        }

        llm_matches = self.list_matches()
        human_votes = self.list_human_votes()

        llm_boards: dict[str, list[dict[str, Any]]] = {}
        human_boards: dict[str, list[dict[str, Any]]] = {}

        for v in VERTICALS:
            v_llm = [m for m in llm_matches if str(m.get("vertical") or "").lower() == v]
            v_hum = [h for h in human_votes if str(h.get("vertical") or "").lower() == v]
            llm_boards[v] = compute_bradley_terry_ratings(
                self._matches_to_bt_inputs(v_llm, snap_tag_map)
            )
            human_boards[v] = compute_bradley_terry_ratings(
                self._matches_to_bt_inputs(v_hum, snap_tag_map)
            )

        llm_boards["overall"] = compute_bradley_terry_ratings(
            self._matches_to_bt_inputs(llm_matches, snap_tag_map)
        )
        human_boards["overall"] = compute_bradley_terry_ratings(
            self._matches_to_bt_inputs(human_votes, snap_tag_map)
        )

        agreement = compute_human_judge_agreement(llm_matches, human_votes)
        agreement_by_vertical = {
            v: compute_human_judge_agreement(
                [m for m in llm_matches if str(m.get("vertical") or "").lower() == v],
                [h for h in human_votes if str(h.get("vertical") or "").lower() == v],
            )
            for v in VERTICALS
        }

        version_tags = sorted(
            {
                *(tag for tag in snap_tag_map.values() if tag),
                *(r["player"] for r in llm_boards["overall"]),
                *(r["player"] for r in human_boards["overall"]),
            }
        )

        return {
            "llm": llm_boards,
            "human": human_boards,
            "agreement": agreement,
            "agreement_by_vertical": agreement_by_vertical,
            "version_tags": version_tags,
            "counts": {
                "llm_matches": len(llm_matches),
                "human_votes": len(human_votes),
            },
        }

    def _snapshot_preview_urls_for_vertical(self, snap: dict[str, Any], vertical: str) -> list[str]:
        """Collect clean immutable preview URLs for a snapshot + vertical (without leaking tag)."""
        art = snap.get("artifact_urls") or {}
        if isinstance(art, dict) and isinstance(art.get(vertical), list) and art[vertical]:
            return [str(u) for u in art[vertical] if isinstance(u, str) and u.strip()]

        ev = (snap.get("eval_results") or {}).get(vertical) or {}
        urls = _extract_preview_urls_list(ev.get("visuals"))
        if urls:
            return urls

        ev_vis = (snap.get("eval_visual_urls") or {}).get(vertical)
        if isinstance(ev_vis, list) and ev_vis:
            return [str(u) for u in ev_vis if isinstance(u, str) and u.strip()]
        return []

    def _snapshot_supports_vertical(self, snap: dict[str, Any], vertical: str) -> bool:
        ev = (snap.get("eval_results") or {}).get(vertical)
        if isinstance(ev, dict) and ev.get("ok") is False:
            return False
        return bool(self._snapshot_preview_urls_for_vertical(snap, vertical))

    def get_next_blind_pair(
        self,
        vertical: str | None = None,
        *,
        seed: int | None = None,
    ) -> dict[str, Any] | None:
        """Select an unvoted blind comparison pair on the same slug & vertical."""
        target_verticals = (
            [vertical.strip().lower()]
            if vertical and vertical.strip().lower() not in ("", "all")
            else list(VERTICALS)
        )
        snapshots = self.list_snapshots()
        if len(snapshots) < 2:
            return None

        human_votes = self.list_human_votes()
        voted_keys: set[tuple[str, str, str]] = set()
        for hv in human_votes:
            sa = str(hv.get("snapshot_a") or hv.get("snapshot_a_id") or "").strip()
            sb = str(hv.get("snapshot_b") or hv.get("snapshot_b_id") or "").strip()
            v = str(hv.get("vertical") or "").strip().lower()
            if sa and sb and v:
                voted_keys.add((min(sa, sb), max(sa, sb), v))

        llm_keys: set[tuple[str, str, str]] = set()
        for lm in self.list_matches():
            sa = str(lm.get("snapshot_a") or lm.get("snapshot_a_id") or "").strip()
            sb = str(lm.get("snapshot_b") or lm.get("snapshot_b_id") or "").strip()
            v = str(lm.get("vertical") or "").strip().lower()
            if sa and sb and v:
                llm_keys.add((min(sa, sb), max(sa, sb), v))

        by_slug: dict[str, list[dict[str, Any]]] = {}
        for s in snapshots:
            by_slug.setdefault(s["slug"], []).append(s)

        diff_tag_candidates: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []
        same_tag_candidates: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []

        for slug, slug_snaps in by_slug.items():
            for v in target_verticals:
                eligible = [s for s in slug_snaps if self._snapshot_supports_vertical(s, v)]
                if len(eligible) < 2:
                    continue
                for i in range(len(eligible)):
                    for j in range(i + 1, len(eligible)):
                        s1, s2 = eligible[i], eligible[j]
                        id1, id2 = s1["snapshot_id"], s2["snapshot_id"]
                        key = (min(id1, id2), max(id1, id2), v)
                        if key in voted_keys:
                            continue
                        has_llm = key in llm_keys
                        if s1.get("version_tag") != s2.get("version_tag"):
                            diff_tag_candidates.append((v, s1, s2, has_llm))
                        else:
                            same_tag_candidates.append((v, s1, s2, has_llm))

        pool = diff_tag_candidates if diff_tag_candidates else same_tag_candidates
        if not pool:
            return None

        llm_overlap_pool = [c for c in pool if c[3]]
        chosen_pool = llm_overlap_pool if llm_overlap_pool else pool

        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        v, s1, s2, _ = rng.choice(chosen_pool)

        pair_list = [s1, s2]
        rng.shuffle(pair_list)
        left_s, right_s = pair_list[0], pair_list[1]

        pair_token = f"bp_{uuid.uuid4().hex}"
        with self._lock:
            pairs = self._read_json(self.blind_pairs_path, {})
            if not isinstance(pairs, dict):
                pairs = {}
            pairs[pair_token] = {
                "pair_token": pair_token,
                "slug": left_s["slug"],
                "vertical": v,
                "left_snapshot_id": left_s["snapshot_id"],
                "right_snapshot_id": right_s["snapshot_id"],
                "created_at": _now_iso(),
                "resolved": False,
            }
            self._write_json(self.blind_pairs_path, pairs)

        video_title = str(left_s.get("video_title") or right_s.get("video_title") or left_s["slug"])
        bench_doc = self._load_benchmark_doc()
        bench_entry = bench_doc.get("videos", {}).get(left_s["slug"])
        if isinstance(bench_entry, dict) and bench_entry.get("title"):
            video_title = str(bench_entry["title"])

        return {
            "pair_token": pair_token,
            "slug": left_s["slug"],
            "video_title": video_title,
            "vertical": v,
            "style_ref_url": left_s.get("style_ref_url") or right_s.get("style_ref_url"),
            "left": {
                "preview_urls": self._snapshot_preview_urls_for_vertical(left_s, v),
            },
            "right": {
                "preview_urls": self._snapshot_preview_urls_for_vertical(right_s, v),
            },
        }

    def resolve_blind_vote(
        self,
        pair_token: str,
        choice: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Resolve a blind vote token back to canonical snapshots and update leaderboard."""
        norm_choice = str(choice or "").strip().lower()
        if norm_choice not in ("left", "right", "tie"):
            raise ValueError(f"Invalid blind vote choice: {choice!r} (expected left|right|tie)")

        with self._lock:
            pairs = self._read_json(self.blind_pairs_path, {})
            if not isinstance(pairs, dict) or pair_token not in pairs:
                raise KeyError(f"Unknown pair_token: {pair_token!r}")
            pair_rec = pairs[pair_token]
            if pair_rec.get("resolved"):
                raise ValueError(f"pair_token already resolved: {pair_token!r}")

            left_id = str(pair_rec["left_snapshot_id"])
            right_id = str(pair_rec["right_snapshot_id"])
            vertical = str(pair_rec["vertical"])
            slug = str(pair_rec["slug"])

            left_snap = self.get_snapshot(left_id)
            right_snap = self.get_snapshot(right_id)
            left_tag = str(left_snap.get("version_tag")) if left_snap else left_id
            right_tag = str(right_snap.get("version_tag")) if right_snap else right_id

            if norm_choice == "left":
                raw_winner = "A"
                winner_tag = left_tag
            elif norm_choice == "right":
                raw_winner = "B"
                winner_tag = right_tag
            else:
                raw_winner = "tie"
                winner_tag = "tie"

            # Canonicalize snapshot_a <= snapshot_b while preserving flipped winner.
            if left_id <= right_id:
                snap_a, snap_b = left_id, right_id
                ver_a, ver_b = left_tag, right_tag
                canon_winner = raw_winner
            else:
                snap_a, snap_b = right_id, left_id
                ver_a, ver_b = right_tag, left_tag
                canon_winner = "B" if raw_winner == "A" else ("A" if raw_winner == "B" else "tie")

            vote = self.record_human_vote(
                {
                    "slug": slug,
                    "vertical": vertical,
                    "snapshot_a": snap_a,
                    "snapshot_b": snap_b,
                    "version_a": ver_a,
                    "version_b": ver_b,
                    "winner": canon_winner,
                    "left_snapshot_id": left_id,
                    "right_snapshot_id": right_id,
                    "choice": norm_choice,
                    "note": str(note or "").strip(),
                    "pair_token": pair_token,
                }
            )

            pair_rec["resolved"] = True
            pair_rec["resolved_at"] = _now_iso()
            pairs[pair_token] = pair_rec
            self._write_json(self.blind_pairs_path, pairs)

            leaderboard = self.get_leaderboard()
            return {
                "ok": True,
                "vote": vote,
                "revealed": {
                    "left_tag": left_tag,
                    "right_tag": right_tag,
                    "winner_tag": winner_tag,
                },
                "leaderboard": leaderboard,
            }
