"""Deterministic Truth Layer — Unified Data Ledger for Video-to-Deck Studio.

Zero LLM calls. Runs in <1.5 s for a 60-minute video (<0.5 ms/shot).
Produces `runs/<slug>/session/ledger.json` conforming strictly to
`docs/schemas/ledger_v2.json`.

Key guarantees:
  1. Separate video clock parser (`parse_video_clock`, 0.1 s float) from
     timing/lap duration parser (`parse_duration_value`, `1:18.432` -> 78.432 s).
  2. Signed & accounting numeric parser (`-$4.3M`, `−14.2%`, `($4.3M)` -> `-4.3e6`),
     spoken number normalization (`"fifteen million"` -> `15e6`,
     `"minus four point three million"` -> `-4.3e6`), `rank_ordinal` (`P1`),
     `delta_s` (`+0.34s`), `bpm` (`70 BPM`), and automatic `polarity_dir`.
  3. Deterministic `frame_kind` classifier (`frame_chart > frame_table >
     frame_overlay > frame_stat_card > frame_ocr > none`) with ASR-matched
     caption removal and talking-head demotion (`face_area >= 0.14` and
     `edge_frac < 0.75`).
  4. 2D Table Reconstructor clustering OCR boxes by y-center (`±0.025`) and
     x-edge/center (`±0.035`) on `frame_table` shots (`>=3 rows x >=2 numeric cols`).
  5. Hard Value-Match Gate: a `visual` anchor attaches ONLY if the normalized
     numeric value (`±1%`, sign-preserving) exists in that shot's cleaned OCR
     (`conf >= 0.55`).
  6. OCR<->ASR Merge (`[-15s, +10s]`):
     - Agreement (`±1%`, same sign): dual-anchor fact (`primary_jump_source="visual"`).
     - Conflict (`>1%` or opposite sign): **ASR IS PRIMARY ON CONFLICT** —
       `primary_value_source="spoken"`, `value=spoken_value`,
       `primary_jump_source="visual"`, and `conflict.flag=True` carrying both
       visual and spoken values/texts so the UI shows `⚠ Audio ... · Slide OCR ...`.
     - Visual-only table/chart/overlay facts still enter with
       `primary_value_source="visual"`, `primary_jump_source="visual"`.
  7. Deterministic Admissibility Gate rejecting hedges, unanchored hype,
     calendar/IDs, bare theorem/equation indices, and sponsor skips — logging
     every rejection in `rejected_facts` with `reject_reason`.
  8. Honest tiers (`T0`, `T1`, `T2`) + deterministic `video_anatomy`.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import tempfile
from pathlib import Path
from typing import Any

# ==============================================================================
# Constants & Priority Maps
# ==============================================================================

FRAME_KIND_PRIORITY: dict[str, float] = {
    "frame_chart": 1.0,
    "frame_table": 2.0,
    "frame_overlay": 3.0,
    "frame_stat_card": 3.5,
    "frame_ocr": 4.0,
    "spoken": 5.0,
    "none": 99.0,
}

OCR_CONF_MIN = 0.55
VALUE_REL_TOL = 0.01  # ±1%

_CURRENCY_SYM_TO_CODE: dict[str, str] = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "usd": "USD",
    "eur": "EUR",
    "gbp": "GBP",
    "jpy": "JPY",
    "dollar": "USD",
    "dollars": "USD",
    "buck": "USD",
    "bucks": "USD",
    "euro": "EUR",
    "euros": "EUR",
    "pound": "GBP",
    "pounds": "GBP",
}

_CURRENCY_CODE_TO_SYM: dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
}

_SCALE_MAP: dict[str, tuple[float, str]] = {
    "k": (1e3, "K"),
    "thousand": (1e3, "K"),
    "m": (1e6, "M"),
    "mn": (1e6, "M"),
    "mm": (1e6, "M"),
    "mil": (1e6, "M"),
    "million": (1e6, "M"),
    "b": (1e9, "B"),
    "bn": (1e9, "B"),
    "bil": (1e9, "B"),
    "billion": (1e9, "B"),
    "t": (1e12, "T"),
    "tn": (1e12, "T"),
    "trillion": (1e12, "T"),
}

_WORD_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_WORD_SCALES: dict[str, tuple[float, str]] = {
    "hundred": (100.0, ""),
    "thousand": (1e3, "K"),
    "million": (1e6, "M"),
    "billion": (1e9, "B"),
    "trillion": (1e12, "T"),
}

_ALL_NUM_WORDS: set[str] = set(_WORD_ONES) | set(_WORD_TENS) | set(_WORD_SCALES) | {"point", "and"}

_STOPWORDS: set[str] = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "it", "its", "this", "that", "these", "those", "we", "our", "you", "your",
    "they", "their", "he", "she", "his", "her", "and", "or", "but", "so", "as",
    "if", "when", "while", "about", "into", "over", "under", "up", "down",
    "out", "off", "just", "only", "very", "more", "most", "less", "than",
    "here", "there", "now", "then", "also", "still", "even", "back", "well",
    "can", "will", "would", "could", "should", "may", "might", "did", "do",
    "does", "got", "get", "came", "come", "went", "go", "see", "saw", "hit",
    "set", "per", "vs", "versus", "total", "value", "number", "data",
}

_LOWER_BETTER_RE = re.compile(
    r"\b(?:"
    r"pit[\s-]?stop|pitstop|lap[\s-]?time|sector|stint[\s-]?time|qualifying|"
    r"latency|p99|p95|p90|p50|ttfb|rtt|delay|wait[\s-]?time|load[\s-]?time|"
    r"response[\s-]?time|execution[\s-]?time|compile[\s-]?time|build[\s-]?time|"
    r"error|err\b|failure|fail[\s-]?rate|bug|defect|crash|downtime|"
    r"churn|attrition|bounce[\s-]?rate|cancellation|dropout|"
    r"uncertainty|noise|jitter|drift|variance|deviation|ppm|ppb|"
    r"cost|expense|opex|capex|cac|burn[\s-]?rate|spend|overhead|debt|deficit|"
    r"rank|ranking|position|standing|gap[\s-]?to|gap\b|behind|penalty|"
    r"mortality|fatality|risk|emission|emissions|co2|carbon|waste|scrap"
    r")\b",
    re.I,
)

_HIGHER_BETTER_RE = re.compile(
    r"\b(?:"
    r"revenue|arr|mrr|sales|income|profit|ebitda|ebit|margin|gross[\s-]?margin|"
    r"net[\s-]?income|operating[\s-]?income|free[\s-]?cash[\s-]?flow|cash[\s-]?flow|"
    r"fcf|eps|arpu|ltv|gmv|bookings|billings|valuation|funding|"
    r"speed|velocity|top[\s-]?speed|km/h|kph|mph|"
    r"accuracy|precision|recall|f1|auc|score|rating|nps|csat|"
    r"throughput|qps|rps|fps|bandwidth|iops|tokens/s|req/s|"
    r"growth|retention|nrr|grr|conversion|ctr|roas|roi|yield|efficiency|"
    r"uptime|availability|sla|capacity|power|frequency|savings|wins|points"
    r")\b",
    re.I,
)

_FINANCE_CURRENCY_CTX_RE = re.compile(
    r"\b(?:revenue|arr|mrr|sales|income|profit|loss|ebitda|ebit|margin|"
    r"cash[\s-]?flow|fcf|opex|capex|cost|expense|budget|spend|funding|"
    r"valuation|debt|burn|earnings|guidance|bookings|billings|gmv|arpu|ltv|cac|"
    r"dollar|dollars|usd|eur|gbp)\b",
    re.I,
)

_PERIOD_RE = re.compile(
    r"\b(?:"
    r"Q[1-4]\s*(?:FY)?\s*(?:'?\d{2}|\d{4})?|"
    r"FY\s*'?\d{2,4}|"
    r"H[12]\s*'?\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}|"
    r"Lap\s+\d+|Stint\s+\d+|Round\s+\d+|Week\s+\d+|Month\s+\d+|Year\s+\d+|"
    r"20[0-3]\d"
    r")\b",
    re.I,
)

_BASIS_RE = re.compile(
    r"\b(YoY|Y/Y|year[\s-]?over[\s-]?year|QoQ|Q/Q|quarter[\s-]?over[\s-]?quarter|"
    r"MoM|M/M|month[\s-]?over[\s-]?month|WoW|YTD|TTM|LTM|CAGR|annualized|run[\s-]?rate|sequential)\b",
    re.I,
)

_ACCOUNTING_BASIS_RE = re.compile(
    r"\b(Non[\s-]?GAAP|GAAP|Adjusted|Pro[\s-]?Forma|IFRS|Constant[\s-]?Currency)\b",
    re.I,
)

_SPONSOR_KW_RE = re.compile(
    r"\b(?:nordvpn|squarespace|brilliant\.org|expressvpn|surfshark|audible|"
    r"athletic[\s-]?greens|ag1|betterhelp|skillshare|hellofresh|manscaped|"
    r"use[\s-]+code|promo[\s-]+code|discount[\s-]+code|sponsored[\s-]+by|sponsor[\s-]+segment)\b",
    re.I,
)

# Vague magnitudes & hedges (explicitly logged as rejected_facts)
_VAGUE_MAGNITUDE_RE = re.compile(
    r"\b(?:"
    r"(?:tens|hundreds|thousands)\s+of\s+(?:thousands|millions|billions|10s|100s|1,?000s|10,?000s)|"
    r"(?:10|100|1,?000|10,?000)s\s+of(?:\s+[a-z]+)?|"
    r"(?:dozens|scores|hundreds|thousands|millions|billions|trillions|tons|loads|bunches)\s+of(?:\s+[a-z]+)?|"
    r"(?:a\s+couple(?:\s+of)?|a\s+few|several|handful\s+of|countless)\s+[a-z]+"
    r")\b",
    re.I,
)

_HEDGE_PREFIX_RE = re.compile(
    r"\b(?:roughly|approximately|approx\.?|ballpark|maybe\s+like|probably\s+like|"
    r"something\s+like|some\s+number\s+of|give\s+or\s+take|around\s+like|i\s+think\s+like)\s*$",
    re.I,
)

_HEDGE_SUFFIX_RE = re.compile(
    r"^\s*(?:or\s+so|ish|-ish|give\s+or\s+take|or\s+something|maybe)\b",
    re.I,
)

# Unanchored hype
_HYPE_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?\s*[x×]\s+(?:better|easier|simpler|smarter|faster\s+guaranteed|"
    r"more\s+awesome|your\s+\w+|insane|crazy|magic|growth\s+hack)\b|"
    r"\b(?:100|110|1000)\s*%\s+(?:magic|guaranteed|free|"
    r"worth|insane|game[\s-]?changer|pure|effort|committed|real|legit|awesome)\b"
    r")",
    re.I,
)

# Discourse meta-time & rhetorical filler (Pilonul 3 — Ledger v2.1)
_META_TIME_CUE_RE = re.compile(
    r"\b(?:"
    r"spend|spending|spent|take|taking|give|giving|have|got|"
    r"about|another|last|next|more|few|couple|remaining|left|"
    r"warning|questions?|q&a|break|clarify|clarification|skip|"
    r"tune\s+out|tune\s+back\s+in|back\s+in|move\s+on|go\s+on|"
    r"talk\s+about|for|in\s+(?:a|\d+|two|three|four|five|ten|fifteen|twenty|thirty)"
    r")\b",
    re.I,
)
_DOMAIN_TIME_CUE_RE = re.compile(
    r"\b(?:"
    r"per\s+second|every\s+second|each\s+second|"
    r"oscillations?|frequency|hertz|hz|ghz|mhz|thz|"
    r"lap|laps|pit|pitstop|pit[\s-]?stop|sector|stint|qualifying|race|pace|gap|delta|f1|"
    r"half[\s-]?life|decay|orbit|light|speed|velocity|acceleration|gravity|relativity|"
    r"clock|clocks|atomic|cesium|strontium|quartz|laser|drift|"
    r"nanosecond|picosecond|femtosecond|microsecond|"
    r"latency|timeout|fps|frame|frames|exposure|shutter|heartbeat|bpm|reaction|experiment|trial|sample"
    r")\b",
    re.I,
)
_EPISTEMIC_FILLER_CUE_RE = re.compile(
    r"\b(?:"
    r"sure|certain|correct|right|true|agree|agreed|undecidable|"
    r"confident|honest|clear|convinced|know|totally|literally|"
    r"absolutely|definitely|probably|formal\s+sense|like|make"
    r")\b",
    re.I,
)
_QUANT_PERCENT_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"growth|margin|revenue|profit|retention|accuracy|precision|recall|"
    r"uptime|availability|completion|coverage|efficiency|capacity|load|"
    r"cpu|gpu|memory|battery|discount|tariff|tax|share|rate|ratio|score|"
    r"yield|probability|chance|odds|cooperate|cooperation|defect|defection|"
    r"win|loss|increase|decrease|drop|gain|return|inflation|interest|"
    r"ownership|equity|allocation|utilization|conversion|churn"
    r")\b",
    re.I,
)
_DISCOURSE_ENUM_RE = re.compile(
    r"\b(?:two|three|four|five|2|3|4|5)\s+(?:things|reasons|ways|examples|questions)\b",
    re.I,
)
_A_MILLION_PCT_RE = re.compile(
    r"\ba\s+(?:million|billion|thousand)\s+percent\b",
    re.I,
)
_SCORING_POINTS_CUE_RE = re.compile(
    r"\b(?:score|scored|scoring|win|won|lose|lost|betray|cooperate|payoff|reward|game|"
    r"lead|ahead|behind|margin|basis|bps|instead\s+of|earn|earned|awarded|penalty|match|tournament)\b",
    re.I,
)
_DISCOURSE_POINTS_CUE_RE = re.compile(
    r"\b(?:make|cover|discuss|mention|highlight|outline|list|main|key|important|following|consider|note|summarize|there\s+are)\b",
    re.I,
)

# Calendar / IDs / Music notation / Resolutions
_DATE_MONTH_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
    re.I,
)
_QUARTER_ID_RE = re.compile(r"\b(?:Q[1-4]|FY\s*'?\d{2,4}|H[12])\b", re.I)
_SPRINT_ID_RE = re.compile(
    r"\b(?:Sprint|Ticket|Issue|PR|Pull\s+Request|Commit|Build|Release|Milestone|"
    r"Chapter|Part|Step|Slide|Phase|Section|Module|Episode|Ep\.?|Season|"
    r"Turn|Corner|Track|Channel|Port|Room|Floor|Gate|Seat|Row|Column|Line|"
    r"Bar|Measure|Fret|String)\s*#?\s*\d+(?:\.\d+)*\b",
    re.I,
)
_VERSION_ID_RE = re.compile(r"\b(?:v|ver\.?|version)\s*\d+(?:\.\d+){1,3}\b", re.I)
_TIME_SIG_RE = re.compile(r"\b(?:2/4|3/4|4/4|5/4|6/8|7/8|9/8|12/8|3/8|2/2)\b")
_FRET_ORDINAL_RE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:fret|string|bar|measure)\b", re.I)
_CHORD_NAME_RE = re.compile(r"\b[A-G][#b♯♭]?(?:m|maj|min|dim|aug|sus|add)?(?:6|7|9|11|13)\b")
_RESOLUTION_RE = re.compile(r"\b(?:480p|720p|1080p|1440p|2160p|4K|8K|16:9|9:16|4:3|21:9)\b", re.I)
_DECADE_RE = re.compile(r"\b(?:18|19|20)\d0s\b")

# Bare theorem / equation / figure indices
_THEOREM_INDEX_RE = re.compile(
    r"\b(?:Theorem|Lemma|Proposition|Corollary|Definition|Axiom|Postulate|"
    r"Equation|Eq\.?|Formula|Proof|Example|Exercise|Problem|Case|"
    r"Figure|Fig\.?|Table|Listing|Algorithm|Remark|Note)\s*(?:\(\s*\d+(?:\.\d+)*\s*\)|#?\d+(?:\.\d+)*)\b",
    re.I,
)

# Duration value: M:SS.mmm or H:MM:SS.mmm (MUST have fractional seconds so clocks are separate)
_DURATION_HMMSS_MS_RE = re.compile(r"(?<!\d)(\d{1,2}):([0-5]\d):([0-5]\d)\.(\d{1,3})(?!\d)")
_DURATION_MMSS_MS_RE = re.compile(r"(?<!\d)(\d{1,2}):([0-5]\d)\.(\d{1,3})(?!\d)")

# Accounting negative: ($4.3M), (14.2%), ($1,250), (4.3 million)
_ACCT_NEG_CURR_RE = re.compile(
    r"\(\s*([$€£¥])\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(K|M|B|T|mn|bn|mm|thousand|million|billion|trillion)?\s*\)",
    re.I,
)
_ACCT_NEG_PCT_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*%\s*\)")
_ACCT_NEG_SCALE_RE = re.compile(
    r"\(\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(K|M|B|T|mn|bn|thousand|million|billion|trillion)\s*\)",
    re.I,
)
_ACCT_NEG_PLAIN_RE = re.compile(r"^\s*\(\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*\)\s*$")

# Signed currency: -$4.3M, −$4.3M, $+15M, $15M, €2.1B, £500K, -4.3M USD
_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9])([+\-−–])?\s*([$€£¥])\s*([+\-−–])?\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s*(K|M|B|T|mn|bn|mm|thousand|million|billion|trillion)\b)?",
    re.I,
)
_CURRENCY_POST_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥])([+\-−–])?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"\s*(K|M|B|T|mn|bn|thousand|million|billion|trillion)?\s*"
    r"(USD|EUR|GBP|JPY|dollars?|euros?|pounds?)\b",
    re.I,
)

# Signed percent: -14.2%, −14.2%, +8.5%, 23.4%
_PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥])([+\-−–])?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|percent|pct\b)",
    re.I,
)

# Rank ordinal: P1, P2, P20, #1 (excluding hex colors)
_RANK_P_RE = re.compile(r"(?<![A-Za-z0-9])P([1-9]\d?)\b")
_RANK_HASH_RE = re.compile(r"(?<![A-Za-z0-9])#([1-9]\d?)\b(?!\s*[a-fA-F0-9]{4})")

# Delta seconds: +0.34s, -1.2s, +0.145 sec
_DELTA_S_RE = re.compile(
    r"(?<![A-Za-z0-9])([+\-−–])\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|ms)\b",
    re.I,
)

# BPM: 70 BPM, 120 bpm
_BPM_RE = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*bpm\b", re.I)

# Scientific notation: 3.0 × 10^-17, 3.0 × 10-17, 10^-18, 10⁻¹⁸, 1.5e-6
_SCI_MANT_POW10_RE = re.compile(
    r"(?<![A-Za-z0-9,])([+\-−])?\s*(\d+(?:\.\d+)?)\s*[×x\*]\s*10"
    r"(?:\^([+\-−]?\d+)|([⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(-[0-9]{1,2}))"
    r"(?:\s*(THz|GHz|MHz|kHz|Hz|ms|ns|µs|us|s|km|cm|mm|nm|m)\b)?"
)
_SCI_POW10_RE = re.compile(
    r"(?<![A-Za-z0-9,])10(?:\^([+\-−]?\d+)|([⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
    r"(?:\s*(THz|GHz|MHz|kHz|Hz|ms|ns|µs|us|s|km|cm|mm|nm|m)\b)?"
)
_SCI_E_RE = re.compile(r"(?<![A-Za-z0-9,])([+\-−])?(\d+(?:\.\d+)?)[eE]([+\-]?\d+)\b")

# General signed number + explicit unit
# Note: scale token (K/M/B/T/million/...) MUST be followed by whitespace before a unit so SI
# prefixes like `km`, `ms`, `mm`, `mg`, `mW`, `kHz`, `MHz`, `THz` are NEVER split as scale multipliers!
_UNIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥.:/#,])([+\-−])?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s*(K|M|B|T|thousand|million|billion|trillion)\s+)?"
    r"\s*(ns/day|km/h|kph|mph|m/s|meters?\s+per\s+second|metres?\s+per\s+second|req/s|tokens/s|gb/s|mb/s|"
    r"terahertz|gigahertz|megahertz|kilohertz|hertz|THz|GHz|MHz|kHz|Hz|"
    r"milliseconds?|nanoseconds?|microseconds?|picoseconds?|femtoseconds?|ms|ns|µs|us|sec|secs|seconds?|s|"
    r"kilometers?|kilometres?|centimeters?|centimetres?|millimeters?|millimetres?|nanometers?|nanometres?|micrometers?|micrometres?|meters?|metres?|"
    r"km|cm|mm|nm|m|kilograms?|milligrams?|grams?|kg|mg|g|lbs?|oz|miles?|feet|ft|"
    r"ppm|ppb|bps|dB|°C|°F|deg|"
    r"TB|GB|MB|KB|gigawatts?|megawatts?|kilowatts?|milliwatts?|watts?|MW|kW|GW|mW|W|"
    r"FPS|QPS|RPS|IOPS|pts|points|laps|users|customers|employees|engineers|"
    r"hours?|hrs?|mins?|minutes?|days?|weeks?|months?|years?|[x×])\b",
    re.I,
)

# Bare signed number (used mainly in tables/charts or after scale word)
_BARE_SCALED_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥.:/#,])([+\-−])?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"\s*(K|M|B|T|thousand|million|billion|trillion)\b",
    re.I,
)
_BARE_TABLE_NUM_RE = re.compile(
    r"^\s*([+\-−–])?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*$"
)

_SUP_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_SUP_ENCODE = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _to_superscript(exp: int) -> str:
    return str(int(exp)).translate(_SUP_ENCODE)


def _format_sci_unicode(value: float) -> str:
    if value == 0.0 or not math.isfinite(value):
        return "0"
    sign = "-" if value < 0 else ""
    av = abs(value)
    exp = math.floor(math.log10(av))
    mant = av / (10.0 ** exp)
    mant_r = round(mant + 1e-12, 2)
    if mant_r >= 10.0:
        mant_r = round(mant_r / 10.0, 2)
        exp += 1
    return f"{sign}{mant_r:.2f} × 10{_to_superscript(exp)}"


def _format_scaled_word(av: float, divisor: float, word: str, sign: str = "") -> str:
    scaled = av / divisor
    s_num = f"{scaled:.3g}"
    if "." in s_num and "e" not in s_num:
        s_num = s_num.rstrip("0").rstrip(".")
    return f"{sign}{s_num} {word}"


# ==============================================================================
# Atomic File Write & Time Parsers (B5)
# ==============================================================================

def atomic_write_json(path: Path | str, data: Any) -> None:
    """Atomically write JSON to `path` via a temp file in the same directory + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def parse_video_clock(s: str | float | int | None) -> float:
    """Parse a video clock timestamp (`H:MM:SS`, `M:SS`, `MM:SS.d`, or float seconds) to 0.1 s float.

    Unlike legacy `_parse_mmss`, splits ONLY on `:` so fractional seconds like
    `1:18.4` parse as `78.4` seconds (NEVER 1h 25m!).
    """
    if s is None:
        return 0.0
    if isinstance(s, (int, float)):
        val = float(s)
        return round(max(0.0, val), 1) if math.isfinite(val) else 0.0
    raw = str(s).strip().strip("[]() ")
    if not raw:
        return 0.0
    if raw.endswith("s") and ":" not in raw:
        raw = raw[:-1].strip()
    if ":" in raw:
        parts = raw.split(":")
        try:
            if len(parts) == 3:
                h = int(parts[0])
                m = int(parts[1])
                sec = float(parts[2])
                return round(max(0.0, h * 3600.0 + m * 60.0 + sec), 1)
            if len(parts) == 2:
                m = int(parts[0])
                sec = float(parts[1])
                return round(max(0.0, m * 60.0 + sec), 1)
        except ValueError:
            return 0.0
    try:
        val = float(raw)
        return round(max(0.0, val), 1) if math.isfinite(val) else 0.0
    except ValueError:
        return 0.0


def format_video_clock(t_s: float, *, include_tenths: bool = False) -> str:
    """Format seconds (`float`) as `MM:SS` or `H:MM:SS` (never `90:00` when >= 1 hour!)."""
    sec = max(0.0, float(t_s or 0.0))
    if include_tenths:
        sec = round(sec, 1)
        whole = int(sec)
        tenths = int(round((sec - whole) * 10))
        if tenths == 10:
            whole += 1
            tenths = 0
        h, rem = divmod(whole, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h}:{m:02d}:{s:02d}.{tenths}"
        return f"{m:02d}:{s:02d}.{tenths}"
    whole = int(round(sec))
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_duration_value(s: str) -> tuple[float, str] | None:
    """Parse a lap/race/split duration (`M:SS.mmm` or `H:MM:SS.mmm`) into `(seconds, canonical_str)`.

    Example: `"1:18.432"` -> `(78.432, "1:18.432")`. NEVER parses as 1h25m!
    Returns `None` if `s` does not contain a fractional duration value.
    """
    if not s:
        return None
    m3 = _DURATION_HMMSS_MS_RE.search(s)
    if m3:
        h, mins, secs, frac = int(m3.group(1)), int(m3.group(2)), int(m3.group(3)), m3.group(4)
        total = h * 3600.0 + mins * 60.0 + secs + int(frac) / (10 ** len(frac))
        canon = f"{h}:{mins:02d}:{secs:02d}.{frac}"
        return round(total, 6), canon
    m2 = _DURATION_MMSS_MS_RE.search(s)
    if m2:
        mins, secs, frac = int(m2.group(1)), int(m2.group(2)), m2.group(3)
        total = mins * 60.0 + secs + int(frac) / (10 ** len(frac))
        canon = f"{mins}:{secs:02d}.{frac}"
        return round(total, 6), canon
    return None


# ==============================================================================
# Numeric Formatting, Polarity & Spoken Number Parsing (B4)
# ==============================================================================

def _normalize_sign(sign_tok: str | None) -> float:
    if sign_tok and sign_tok.strip() in ("-", "−", "–", "—"):
        return -1.0
    return 1.0


def _scale_mult(scale_tok: str | None) -> tuple[float, str | None]:
    if not scale_tok:
        return 1.0, None
    key = scale_tok.strip().lower()
    if key in _SCALE_MAP:
        mult, canon = _SCALE_MAP[key]
        return mult, canon
    return 1.0, None


def format_fact_display(
    value: float,
    unit: str,
    value_format: str,
    *,
    currency: str | None = None,
    scale: str | None = None,
    raw_fallback: str = "",
) -> str:
    """Produce a crisp, sign-preserving display string for a normalized fact."""
    if value_format == "duration_mmss_ms":
        if raw_fallback and ":" in raw_fallback:
            return raw_fallback
        mins = int(abs(value) // 60)
        rem = abs(value) - mins * 60
        sign = "-" if value < 0 else ""
        return f"{sign}{mins}:{rem:06.3f}"
    if value_format == "rank_ordinal":
        return f"P{int(round(value))}"
    if value_format == "bpm":
        v = f"{int(round(value))}" if abs(value - round(value)) < 1e-6 else f"{value:.1f}"
        return f"{v} BPM"
    if value_format == "delta_s":
        sign = "+" if value >= 0 else "-"
        av = abs(value)
        num = f"{av:.3f}".rstrip("0").rstrip(".")
        return f"{sign}{num}{unit or 's'}"
    if value_format == "percent":
        num = f"{value:+.4g}" if raw_fallback.strip().startswith("+") else f"{value:.4g}"
        if abs(value) >= 1000:
            num = f"{value:,.1f}"
        elif abs(value - round(value)) < 1e-6:
            num = f"{int(round(value))}"
            if raw_fallback.strip().startswith("+") and value > 0:
                num = "+" + num
        else:
            num = f"{value:.2f}".rstrip("0").rstrip(".")
            if raw_fallback.strip().startswith("+") and value > 0:
                num = "+" + num
        return f"{num}%"
    if value_format == "currency":
        sym = _CURRENCY_CODE_TO_SYM.get(currency or unit, "$")
        sign = "-" if value < 0 else ("+" if raw_fallback.strip().startswith("+") else "")
        av = abs(value)
        if av >= 1e12:
            scaled, suf = av / 1e12, "T"
        elif av >= 1e9:
            scaled, suf = av / 1e9, "B"
        elif av >= 1e6:
            scaled, suf = av / 1e6, "M"
        elif av >= 1e3 and (scale == "K" or av >= 10_000):
            scaled, suf = av / 1e3, "K"
        else:
            scaled, suf = av, ""
        if suf:
            num = f"{scaled:.2f}".rstrip("0").rstrip(".")
        elif abs(scaled - round(scaled)) < 1e-6:
            num = f"{int(round(scaled)):,}"
        else:
            num = f"{scaled:,.2f}"
        return f"{sign}{sym}{num}{suf}"

    # Generic number (Editorial Human Formatting — Ledger v2.1)
    av = abs(value)
    sign = "-" if value < 0 else ""
    if av >= 1e15:
        num = _format_sci_unicode(value)
    elif 1e12 <= av < 1e15:
        if float(f"{(av / 1e12):.3g}") >= 1000.0:
            num = _format_sci_unicode(value)
        else:
            num = _format_scaled_word(av, 1e12, "trillion", sign)
    elif 1e9 <= av < 1e12:
        if float(f"{(av / 1e9):.3g}") >= 1000.0:
            num = f"{sign}1 trillion"
        else:
            num = _format_scaled_word(av, 1e9, "billion", sign)
    elif 1e6 <= av < 1e9:
        if float(f"{(av / 1e6):.3g}") >= 1000.0:
            num = f"{sign}1 billion"
        else:
            num = _format_scaled_word(av, 1e6, "million", sign)
    elif 0 < av < 1e-3:
        num = _format_sci_unicode(value)
    elif abs(value - round(value)) < 1e-6:
        num = f"{int(round(value)):,}"
    elif av >= 1000.0:
        num = f"{value:,.2f}".rstrip("0").rstrip(".")
    else:
        num = f"{value:,.4g}"
    if unit and unit not in ("number", "count", ""):
        return f"{num} {unit}" if len(unit) > 1 or unit in ("s", "m", "g", "W") else f"{num}{unit}"
    return num


def infer_polarity_dir(context: str, unit: str = "", value_format: str = "number") -> str:
    """Infer whether lower or higher values are better for this metric."""
    if value_format in ("duration_mmss_ms", "rank_ordinal"):
        return "lower_better"
    if value_format == "bpm":
        return "neutral"
    blob = f"{context} {unit}".strip()
    if value_format == "delta_s":
        # Motorsport / latency deltas: negative delta (-0.34s) is faster = lower_better
        if re.search(r"\b(lap|pit|sector|gap|race|qualifying|latency|time|stint)\b", blob, re.I) or unit in ("s", "ms"):
            return "lower_better"
    # Check higher_better financial income/profit/margin BEFORE generic 'loss' substring
    has_higher = bool(_HIGHER_BETTER_RE.search(blob))
    has_lower = bool(_LOWER_BETTER_RE.search(blob))
    if has_lower and not has_higher:
        return "lower_better"
    if has_higher and not has_lower:
        return "higher_better"
    if has_lower and has_higher:
        # Specific disambiguation: pit stop / lap time / latency / churn / uncertainty / error / ppm / cost win lower_better
        if re.search(r"\b(pit[\s-]?stop|lap[\s-]?time|latency|error|churn|uncertainty|ppm|cost|opex|rank)\b", blob, re.I):
            return "lower_better"
        return "higher_better"
    return "neutral"


def _normalize_basis(text: str) -> str | None:
    m = _BASIS_RE.search(text or "")
    if not m:
        return None
    raw = m.group(1).lower().replace("-", " ").replace("/", "")
    if raw in ("yoy", "yy", "year over year"):
        return "YoY"
    if raw in ("qoq", "qq", "quarter over quarter", "sequential"):
        return "QoQ"
    if raw in ("mom", "mm", "month over month"):
        return "MoM"
    if raw == "wow":
        return "WoW"
    if raw in ("ytd", "ttm", "ltm", "cagr"):
        return raw.upper()
    if "run" in raw:
        return "run-rate"
    if "annual" in raw:
        return "annualized"
    return m.group(1)


def _normalize_accounting_basis(text: str) -> str | None:
    m = _ACCOUNTING_BASIS_RE.search(text or "")
    if not m:
        return None
    raw = m.group(1).lower().replace("-", " ")
    if "non" in raw and "gaap" in raw:
        return "Non-GAAP"
    if raw == "gaap":
        return "GAAP"
    if "adjust" in raw:
        return "Adjusted"
    if "pro" in raw:
        return "Pro Forma"
    if raw == "ifrs":
        return "IFRS"
    if "constant" in raw:
        return "Constant Currency"
    return m.group(1)


def _extract_period(text: str) -> str | None:
    m = _PERIOD_RE.search(text or "")
    return re.sub(r"\s+", " ", m.group(0)).strip() if m else None


def _extract_entity_from_context(text: str, span_start: int, span_end: int) -> str | None:
    """Extract a concise entity/metric name around a numeric mention."""
    before = text[max(0, span_start - 64) : span_start]
    # Trim to last clause boundary
    before = re.split(r"[.!?;,\n]|\b(?:and|but|while|whereas|versus|vs\.?)\b", before)[-1]
    before = re.sub(r"\b(?:was|were|is|are|at|of|to|by|in|about|came\s+in\s+at|reached|hit|dropped\s+to|rose\s+to|grew\s+to|fell\s+to|reported|posted|logged|clocked|recorded|had|has|with|roughly|approximately)\b", " ", before, flags=re.I)
    before = re.sub(r"[:\-–—=]+$", " ", before)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'/-]*", before) if w.lower() not in _STOPWORDS]
    if words:
        return " ".join(words[-4:]).strip()
    after = text[span_end : min(len(text), span_end + 48)]
    after = re.split(r"[.!?;,\n]", after)[0]
    words_after = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'/-]*", after) if w.lower() not in _STOPWORDS]
    if words_after:
        return " ".join(words_after[:3]).strip()
    return None


def _parse_spoken_word_value(tokens: list[str]) -> tuple[float, str | None] | None:
    """Parse a clean list of English number words into `(value, scale_str)`.

    Examples:
      ['fifteen', 'million'] -> (15000000.0, 'M')
      ['four', 'point', 'three', 'million'] -> (4300000.0, 'M')
      ['one', 'point', 'nine', 'two'] -> (1.92, None)
      ['two', 'hundred', 'and', 'fifty', 'thousand'] -> (250000.0, 'K')
    """
    if not tokens:
        return None
    # Reject bare scale word with no leading number (e.g., ['million'])
    if tokens[0] in _WORD_SCALES:
        return None

    total = 0.0
    current = 0.0
    scale_label: str | None = None
    idx = 0
    n = len(tokens)
    saw_number = False

    while idx < n:
        tok = tokens[idx]
        if tok == "and":
            idx += 1
            continue
        if tok == "point":
            idx += 1
            dec_digits: list[str] = []
            while idx < n and tokens[idx] in _WORD_ONES and _WORD_ONES[tokens[idx]] < 10:
                dec_digits.append(str(_WORD_ONES[tokens[idx]]))
                idx += 1
            if dec_digits:
                current += float("0." + "".join(dec_digits))
                saw_number = True
            continue
        if tok in _WORD_ONES:
            current += _WORD_ONES[tok]
            saw_number = True
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
            saw_number = True
        elif tok == "hundred":
            if current == 0:
                current = 1.0
            current *= 100.0
            saw_number = True
        elif tok in _WORD_SCALES:
            mult, slab = _WORD_SCALES[tok]
            if current == 0:
                return None
            total += current * mult
            current = 0.0
            scale_label = slab
            saw_number = True
        else:
            break
        idx += 1

    if not saw_number:
        return None
    val = total + current
    return val, scale_label


def _extract_spoken_word_numbers(text: str, used_spans: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Find spelled-out English numbers (e.g. 'minus four point three million', 'fifteen million')."""
    results: list[dict[str, Any]] = []
    # Tokenize words with spans
    word_matches = list(re.finditer(r"[A-Za-z]+(?:-[A-Za-z]+)?", text))
    i = 0
    n = len(word_matches)
    while i < n:
        wm = word_matches[i]
        span_start = wm.start()
        raw_w = wm.group(0).lower()
        # Split hyphenated number words like "twenty-four"
        sub_words = raw_w.split("-")
        sign = 1.0
        sign_word = ""
        j = i

        if raw_w in ("minus", "negative"):
            sign = -1.0
            sign_word = raw_w
            j = i + 1
            if j >= n:
                i += 1
                continue
            raw_w = word_matches[j].group(0).lower()
            sub_words = raw_w.split("-")

        if not all(sw in _ALL_NUM_WORDS for sw in sub_words) or sub_words[0] in ("and", "point") or sub_words[0] in _WORD_SCALES:
            i += 1
            continue

        # Collect contiguous number-word tokens
        collected: list[str] = []
        end_idx = j
        while end_idx < n:
            cur_m = word_matches[end_idx]
            # Ensure only whitespace/punctuation-free gap between tokens
            if end_idx > j:
                gap = text[word_matches[end_idx - 1].end() : cur_m.start()]
                if not re.fullmatch(r"[\s-]+", gap):
                    break
            parts = cur_m.group(0).lower().split("-")
            if all(p in _ALL_NUM_WORDS for p in parts):
                collected.extend(parts)
                end_idx += 1
            else:
                break

        # Strip trailing 'and' or 'point'
        while collected and collected[-1] in ("and", "point"):
            collected.pop()
            end_idx -= 1

        if not collected:
            i += 1
            continue

        span_end = word_matches[end_idx - 1].end()
        if any(not (span_end <= us or span_start >= ue) for us, ue in used_spans):
            i = end_idx
            continue

        parsed = _parse_spoken_word_value(collected)
        if parsed is None:
            i = end_idx
            continue
        val, scale_label = parsed

        # Inspect immediately following unit/currency word
        unit = ""
        currency: str | None = None
        value_format = "number"
        if end_idx < n:
            nxt_m = word_matches[end_idx]
            gap = text[span_end : nxt_m.start()]
            if re.fullmatch(r"\s+", gap):
                nxt_l = nxt_m.group(0).lower()
                if nxt_l in ("percent", "percentage"):
                    unit = "%"
                    value_format = "percent"
                    span_end = nxt_m.end()
                elif nxt_l in ("dollar", "dollars", "buck", "bucks", "usd"):
                    unit = "USD"
                    currency = "USD"
                    value_format = "currency"
                    span_end = nxt_m.end()
                elif nxt_l in ("euro", "euros", "eur"):
                    unit = "EUR"
                    currency = "EUR"
                    value_format = "currency"
                    span_end = nxt_m.end()
                elif nxt_l in ("pound", "pounds", "gbp"):
                    unit = "GBP"
                    currency = "GBP"
                    value_format = "currency"
                    span_end = nxt_m.end()
                elif nxt_l in ("second", "seconds", "sec", "secs"):
                    unit = "s"
                    span_end = nxt_m.end()
                elif nxt_l in ("millisecond", "milliseconds", "ms"):
                    unit = "ms"
                    span_end = nxt_m.end()
                elif nxt_l in ("bpm",):
                    unit = "BPM"
                    value_format = "bpm"
                    span_end = nxt_m.end()
                elif nxt_l in ("million", "billion", "thousand"):
                    pass  # already consumed
                elif nxt_l in ("km", "kilometers", "kilometres", "meters", "metres", "centimeters", "percent", "ppm", "users", "customers", "hours", "minutes", "days", "years", "laps", "points"):
                    unit_norm = {
                        "kilometers": "km", "kilometres": "km", "meters": "m",
                        "metres": "m", "centimeters": "cm",
                    }.get(nxt_l, nxt_l)
                    unit = unit_norm
                    span_end = nxt_m.end()

        # Check preceding sign/loss cue if not already negative
        before_window = text[max(0, span_start - 30) : span_start]
        if sign > 0 and re.search(r"\b(?:loss\s+of|net\s+loss\s+of|deficit\s+of|down\s+by|down|minus|negative)\s*$", before_window, re.I):
            if unit in ("USD", "EUR", "GBP", "%") or scale_label in ("M", "B", "K", "T"):
                sign = -1.0

        # Require scale, decimal, explicit unit, or currency for spoken words
        # (so prose like "one thing", "two reasons", "three points" doesn't flood facts)
        has_decimal = "point" in collected
        has_scale = scale_label is not None
        if not (has_scale or has_decimal or unit or sign_word):
            i = end_idx
            continue

        # If spoken number has M/B/T scale with no explicit unit, check if currency context applies
        if not unit and has_scale and _FINANCE_CURRENCY_CTX_RE.search(text):
            unit = "USD"
            currency = "USD"
            value_format = "currency"

        signed_val = sign * val
        raw_sub = text[span_start:span_end]
        results.append({
            "span": (span_start, span_end),
            "raw_text": raw_sub,
            "value": signed_val,
            "unit": unit or "number",
            "scale": scale_label,
            "value_format": value_format,
            "currency": currency,
            "display_text": format_fact_display(
                signed_val, unit or "", value_format, currency=currency, scale=scale_label, raw_fallback=raw_sub
            ),
        })
        used_spans.append((span_start, span_end))
        i = end_idx
    return results


# ==============================================================================
# Numeric Extraction + Admissibility Gate
# ==============================================================================

def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return not (a[1] <= b[0] or a[0] >= b[1])


def _is_inside_spans(span: tuple[int, int], ranges: list[tuple[int, int]]) -> bool:
    return any(r[0] <= span[0] and span[1] <= r[1] for r in ranges)


def _check_exclusion_reason(
    text: str,
    span: tuple[int, int],
    raw_tok: str,
    value: float,
    unit: str,
    value_format: str,
    *,
    is_table_cell: bool = False,
    source: str | None = None,
    context_text: str | None = None,
) -> str | None:
    """Return a non-empty `reject_reason` if this numeric mention is inadmissible."""
    s, e = span
    before = text[max(0, s - 32) : s]
    after = text[e : min(len(text), e + 32)]
    local = text[max(0, s - 28) : min(len(text), e + 28)]
    ctx = context_text if context_text is not None else text
    is_spoken_like = (source != "visual") and (not is_table_cell)

    # 1. Theorem / equation / figure indices
    for m in _THEOREM_INDEX_RE.finditer(text):
        if _spans_overlap(span, (m.start(), m.end())):
            return "theorem_or_equation_index"

    # 2. Discourse meta-time (talk logistics/pacing rather than domain science/sports)
    u_low = (unit or "").strip().lower()
    if (
        is_spoken_like
        and u_low in ("s", "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes")
        and value_format not in ("duration_mmss_ms", "delta_s")
    ):
        time_win = text[max(0, s - 75) : min(len(text), e + 75)]
        if _META_TIME_CUE_RE.search(time_win) and not _DOMAIN_TIME_CUE_RE.search(ctx):
            return "discourse_meta_time"

    # 3. Rhetorical filler (colloquial 100%/1000%/million% + bare discourse enumerations)
    if is_spoken_like:
        if u_low == "%" and value in (100.0, 110.0, 1000.0, 1_000_000.0):
            if not _QUANT_PERCENT_SUBJECT_RE.search(ctx):
                if _EPISTEMIC_FILLER_CUE_RE.search(ctx) or (source == "spoken" and len(text.strip()) <= 20):
                    return "rhetorical_filler"
        if u_low in ("things", "reasons", "ways", "examples", "questions") and 1.0 <= abs(value) <= 10.0:
            return "rhetorical_filler"
        if u_low in ("points", "pts") and 1.0 <= abs(value) <= 10.0:
            if _DISCOURSE_POINTS_CUE_RE.search(ctx) or not _SCORING_POINTS_CUE_RE.search(ctx):
                return "rhetorical_filler"

    # 4. Unanchored hype ("10x better", "100% magic")
    for m in _HYPE_RE.finditer(text):
        if _spans_overlap(span, (m.start(), m.end())):
            return "unanchored_hype"
    if unit.lower() in ("x", "×") and not is_table_cell:
        if re.search(r"\b(?:better|easier|faster|more|growth|hack|magic|insane|crazy)\b", after, re.I):
            # Allow concrete scientific/engineering baselines like "56,000x faster than cesium"
            if not re.search(r"\bthan\s+[A-Za-z0-9]", after, re.I):
                return "unanchored_hype"

    # 5. Hedges ("roughly 50", "100 or so", "approximately ...")
    if not is_table_cell:
        if _HEDGE_PREFIX_RE.search(before) or _HEDGE_SUFFIX_RE.search(after):
            return "hedge_vague_magnitude"
        if _VAGUE_MAGNITUDE_RE.search(local):
            # If this mention overlaps the vague magnitude itself
            for m in _VAGUE_MAGNITUDE_RE.finditer(text):
                if _spans_overlap(span, (m.start(), m.end())):
                    return "hedge_vague_magnitude"

    # 6. Calendar dates, quarters, sprints, versions, music time signatures, frets, resolutions, decades
    for pat in (_DATE_MONTH_RE, _QUARTER_ID_RE, _SPRINT_ID_RE, _VERSION_ID_RE, _TIME_SIG_RE, _FRET_ORDINAL_RE, _CHORD_NAME_RE, _RESOLUTION_RE, _DECADE_RE):
        for m in pat.finditer(text):
            if _spans_overlap(span, (m.start(), m.end())):
                return "calendar_or_id"

    # Standalone calendar years (1900..2099) without currency/percent/unit
    if (
        value_format == "number"
        and unit in ("", "number")
        and float(value).is_integer()
        and 1900 <= int(value) <= 2099
        and not is_table_cell
    ):
        return "calendar_or_id"

    return None


def extract_numeric_mentions(
    text: str,
    *,
    is_table_cell: bool = False,
    table_currency: str | None = None,
    table_scale: str | None = None,
    context_text: str | None = None,
    source: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically extract `(admissible_mentions, rejected_mentions)` from a text string."""
    if not text or not text.strip():
        return [], []

    ctx_full = context_text if context_text is not None else text
    used_spans: list[tuple[int, int]] = []
    admissible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    def _record_rejected(raw_sub: str, reason: str, span: tuple[int, int], val: float | None = None) -> None:
        rejected.append({
            "raw_text": raw_sub.strip(),
            "value": val,
            "reject_reason": reason,
            "span": list(span),
        })

    # Pre-scan & log excluded calendar/ID/theorem/vague/hype/filler tokens so `rejected_facts` is auditable
    pre_excluded_spans: list[tuple[int, int]] = []
    if not is_table_cell:
        pre_patterns: list[tuple[re.Pattern[str], str]] = [
            (_VAGUE_MAGNITUDE_RE, "hedge_vague_magnitude"),
            (_HYPE_RE, "unanchored_hype"),
            (_THEOREM_INDEX_RE, "theorem_or_equation_index"),
            (_SPRINT_ID_RE, "calendar_or_id"),
            (_VERSION_ID_RE, "calendar_or_id"),
            (_DATE_MONTH_RE, "calendar_or_id"),
            (_TIME_SIG_RE, "calendar_or_id"),
            (_FRET_ORDINAL_RE, "calendar_or_id"),
            (_CHORD_NAME_RE, "calendar_or_id"),
            (_RESOLUTION_RE, "calendar_or_id"),
            (_DECADE_RE, "calendar_or_id"),
        ]
        if source != "visual":
            pre_patterns.extend([
                (_A_MILLION_PCT_RE, "rhetorical_filler"),
                (_DISCOURSE_ENUM_RE, "rhetorical_filler"),
            ])
        for pat, reason in pre_patterns:
            for m in pat.finditer(text):
                sp = (m.start(), m.end())
                if any(_spans_overlap(sp, prev) for prev in pre_excluded_spans):
                    continue
                pre_excluded_spans.append(sp)
                used_spans.append(sp)
                _record_rejected(m.group(0), reason, sp)

        # Log standalone Quarter IDs (`Q4`) only if the text contains no other admissible number on that token
        for m in _QUARTER_ID_RE.finditer(text):
            sp = (m.start(), m.end())
            if not any(_spans_overlap(sp, prev) for prev in pre_excluded_spans):
                pre_excluded_spans.append(sp)
                used_spans.append(sp)
                _record_rejected(m.group(0), "calendar_or_id", sp)

    def _add_candidate(
        span: tuple[int, int],
        raw_sub: str,
        value: float,
        unit: str,
        value_format: str,
        *,
        scale: str | None = None,
        currency: str | None = None,
        display_text: str | None = None,
    ) -> None:
        if not math.isfinite(float(value)):
            return
        if any(_spans_overlap(span, u) for u in used_spans):
            return
        reason = _check_exclusion_reason(
            text, span, raw_sub, value, unit, value_format,
            is_table_cell=is_table_cell, source=source, context_text=ctx_full,
        )
        used_spans.append(span)
        if reason is not None:
            _record_rejected(raw_sub, reason, span, val=value)
            return
        disp = display_text or format_fact_display(
            value, unit, value_format, currency=currency, scale=scale, raw_fallback=raw_sub
        )
        admissible.append({
            "span": span,
            "raw_text": raw_sub.strip(),
            "display_text": disp,
            "value": float(value),
            "unit": unit,
            "scale": scale,
            "value_format": value_format,
            "currency": currency,
            "polarity_dir": infer_polarity_dir(ctx_full, unit, value_format),
            "entity": None if is_table_cell else _extract_entity_from_context(ctx_full, span[0], span[1]),
            "period": _extract_period(ctx_full),
            "basis": _normalize_basis(ctx_full),
            "accounting_basis": _normalize_accounting_basis(ctx_full),
        })

    # 1. Lap / split durations: 1:18.432 (MUST run before generic regexes!)
    for pat in (_DURATION_HMMSS_MS_RE, _DURATION_MMSS_MS_RE):
        for m in pat.finditer(text):
            parsed = parse_duration_value(m.group(0))
            if parsed:
                secs, canon = parsed
                _add_candidate(
                    (m.start(), m.end()),
                    m.group(0),
                    secs,
                    "s",
                    "duration_mmss_ms",
                    display_text=canon,
                )

    # 2. Accounting parenthetical negatives: ($4.3M), (14.2%), (4.3M)
    for m in _ACCT_NEG_CURR_RE.finditer(text):
        sym, intp, decp, sc = m.group(1), m.group(2), m.group(3), m.group(4)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        if canon_scale is None and is_table_cell and table_scale:
            mult, canon_scale = _scale_mult(table_scale)
        curr = _CURRENCY_SYM_TO_CODE.get(sym, "USD")
        val = -(base * mult)
        _add_candidate((m.start(), m.end()), m.group(0), val, curr, "currency", scale=canon_scale, currency=curr)

    for m in _ACCT_NEG_PCT_RE.finditer(text):
        val = -float(m.group(1))
        _add_candidate((m.start(), m.end()), m.group(0), val, "%", "percent")

    for m in _ACCT_NEG_SCALE_RE.finditer(text):
        intp, decp, sc = m.group(1), m.group(2), m.group(3)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        val = -(base * mult)
        curr = table_currency or ("USD" if _FINANCE_CURRENCY_CTX_RE.search(ctx_full) else None)
        vfmt = "currency" if curr else "number"
        _add_candidate((m.start(), m.end()), m.group(0), val, curr or "number", vfmt, scale=canon_scale, currency=curr)

    # Plain parenthetical negative inside a table cell like `(4.3)` under `($ in millions)`
    if is_table_cell:
        m_plain = _ACCT_NEG_PLAIN_RE.match(text)
        if m_plain:
            base = float(m_plain.group(1).replace(",", ""))
            mult, canon_scale = _scale_mult(table_scale)
            val = -(base * mult)
            curr = table_currency
            vfmt = "currency" if curr else "number"
            _add_candidate((m_plain.start(), m_plain.end()), text.strip(), val, curr or "number", vfmt, scale=canon_scale, currency=curr)

    # 3. Signed currency: -$4.3M, −$4.3M, $15M, 15M USD
    for m in _CURRENCY_RE.finditer(text):
        s1, sym, s2, intp, decp, sc = m.groups()
        sign = -1.0 if (_normalize_sign(s1) < 0 or _normalize_sign(s2) < 0) else 1.0
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        if canon_scale is None and is_table_cell and table_scale:
            mult, canon_scale = _scale_mult(table_scale)
        # Check "loss of $4.3M" if no explicit sign
        if sign > 0 and not is_table_cell:
            pre = text[max(0, m.start() - 24) : m.start()]
            if re.search(r"\b(?:loss\s+of|net\s+loss\s+of|deficit\s+of|minus|negative)\s*$", pre, re.I):
                sign = -1.0
        curr = _CURRENCY_SYM_TO_CODE.get(sym, "USD")
        val = sign * base * mult
        _add_candidate((m.start(), m.end()), m.group(0), val, curr, "currency", scale=canon_scale, currency=curr)

    for m in _CURRENCY_POST_RE.finditer(text):
        s1, intp, decp, sc, cur_word = m.groups()
        sign = _normalize_sign(s1)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        curr = _CURRENCY_SYM_TO_CODE.get(cur_word.lower(), "USD")
        val = sign * base * mult
        _add_candidate((m.start(), m.end()), m.group(0), val, curr, "currency", scale=canon_scale, currency=curr)

    # 4. Signed percent: -14.2%, −14.2%, +8.5%
    for m in _PERCENT_RE.finditer(text):
        s1, intp, decp, _ = m.groups()
        sign = _normalize_sign(s1)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        if sign > 0 and not is_table_cell:
            pre = text[max(0, m.start() - 24) : m.start()]
            if re.search(r"\b(?:down|fell|dropped|declined|minus|negative)\s+(?:by\s+)?$", pre, re.I):
                sign = -1.0
        val = sign * base
        _add_candidate((m.start(), m.end()), m.group(0), val, "%", "percent")

    # 5. BPM: 70 BPM, 120 BPM
    for m in _BPM_RE.finditer(text):
        val = float(m.group(1))
        _add_candidate((m.start(), m.end()), m.group(0), val, "BPM", "bpm")

    # 6. Delta seconds: +0.34s, -1.2s
    for m in _DELTA_S_RE.finditer(text):
        s1, num_s, u_raw = m.groups()
        sign = _normalize_sign(s1)
        val = sign * float(num_s)
        u_norm = "ms" if u_raw.lower() == "ms" else "s"
        _add_candidate((m.start(), m.end()), m.group(0), val, u_norm, "delta_s")

    # 7. Rank ordinals: P1, P2, #1
    for m in _RANK_P_RE.finditer(text):
        rank_n = int(m.group(1))
        if 1 <= rank_n <= 30:
            _add_candidate((m.start(), m.end()), m.group(0), float(rank_n), "rank", "rank_ordinal", display_text=f"P{rank_n}")

    for m in _RANK_HASH_RE.finditer(text):
        rank_n = int(m.group(1))
        if 1 <= rank_n <= 30 and re.search(r"\b(?:rank|ranked|position|place|spot|seed|driver|finish|grid|top)\b", ctx_full, re.I):
            _add_candidate((m.start(), m.end()), m.group(0), float(rank_n), "rank", "rank_ordinal", display_text=f"#{rank_n}")

    # 8. Scientific notation: 3.0 × 10^-17, 10^-18, 10⁻¹⁸, 1.5e-6
    def _canon_unit(u_raw: str) -> str:
        u_low = re.sub(r"\s+", " ", (u_raw or "").strip()).lower()
        return {
            "sec": "s", "secs": "s", "second": "s", "seconds": "s", "s": "s",
            "millisecond": "ms", "milliseconds": "ms", "ms": "ms",
            "nanosecond": "ns", "nanoseconds": "ns", "ns": "ns",
            "microsecond": "µs", "microseconds": "µs", "us": "µs", "µs": "µs",
            "picosecond": "ps", "picoseconds": "ps",
            "femtosecond": "fs", "femtoseconds": "fs",
            "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
            "min": "min", "mins": "min", "minute": "min", "minutes": "min",
            "day": "days", "week": "weeks", "month": "months", "year": "years",
            "meter": "m", "meters": "m", "metre": "m", "metres": "m", "m": "m",
            "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km", "km": "km",
            "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm", "cm": "cm",
            "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm", "mm": "mm",
            "nanometer": "nm", "nanometers": "nm", "nanometre": "nm", "nanometres": "nm", "nm": "nm",
            "micrometer": "µm", "micrometers": "µm", "micrometre": "µm", "micrometres": "µm",
            "meter per second": "m/s", "meters per second": "m/s",
            "metre per second": "m/s", "metres per second": "m/s", "m/s": "m/s",
            "hertz": "Hz", "hz": "Hz",
            "kilohertz": "kHz", "khz": "kHz",
            "megahertz": "MHz", "mhz": "MHz",
            "gigahertz": "GHz", "ghz": "GHz",
            "terahertz": "THz", "thz": "THz",
            "kilogram": "kg", "kilograms": "kg", "kg": "kg",
            "milligram": "mg", "milligrams": "mg", "mg": "mg",
            "gram": "g", "grams": "g", "g": "g",
            "watt": "W", "watts": "W", "w": "W",
            "milliwatt": "mW", "milliwatts": "mW", "mw": "MW" if (u_raw or "").startswith("M") else "mW",
            "kilowatt": "kW", "kilowatts": "kW", "kw": "kW",
            "megawatt": "MW", "megawatts": "MW",
            "gigawatt": "GW", "gigawatts": "GW", "gw": "GW",
            "mile": "miles", "ft": "ft", "feet": "ft",
            "×": "x", "kph": "km/h",
        }.get(u_low, u_raw)

    for m in _SCI_MANT_POW10_RE.finditer(text):
        s1, mant, exp_a, exp_b, exp_c, u_raw = m.groups()
        exp_str = (exp_a or exp_b or exp_c or "").translate(_SUP_TRANS).replace("−", "-")
        try:
            exp = int(exp_str)
            val = _normalize_sign(s1) * float(mant) * (10.0 ** exp)
            if math.isfinite(val):
                u_norm = _canon_unit(u_raw) if u_raw else "number"
                disp = format_fact_display(val, u_norm, "number")
                _add_candidate((m.start(), m.end()), m.group(0), val, u_norm, "number", display_text=disp)
        except (ValueError, OverflowError):
            pass

    for m in _SCI_POW10_RE.finditer(text):
        exp_a, exp_b, u_raw = m.groups()
        exp_str = (exp_a or exp_b or "").translate(_SUP_TRANS).replace("−", "-")
        try:
            exp = int(exp_str)
            val = 10.0 ** exp
            if math.isfinite(val):
                u_norm = _canon_unit(u_raw) if u_raw else "number"
                disp = f"10{_to_superscript(exp)}" + (f" {u_norm}" if u_raw else "")
                _add_candidate((m.start(), m.end()), m.group(0), val, u_norm, "number", display_text=disp)
        except (ValueError, OverflowError):
            pass

    for m in _SCI_E_RE.finditer(text):
        s1, mant, exp_s = m.groups()
        try:
            val = _normalize_sign(s1) * float(f"{mant}e{exp_s}")
            if math.isfinite(val):
                _add_candidate((m.start(), m.end()), m.group(0), val, "number", "number")
        except (ValueError, OverflowError):
            pass

    # 9. General signed number + explicit unit (e.g. 1.92s, 518 THz, 10 ppm, 80 km, 25 ns/day, 4,326 meters)
    for m in _UNIT_NUM_RE.finditer(text):
        s1, intp, decp, sc, u_raw = m.groups()
        sign = _normalize_sign(s1)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        u_canon = _canon_unit(u_raw)
        val = sign * base * mult
        _add_candidate((m.start(), m.end()), m.group(0), val, u_canon, "number", scale=canon_scale)

    # 10. Scaled bare numbers (e.g. "4.3M", "-15 million")
    for m in _BARE_SCALED_NUM_RE.finditer(text):
        s1, intp, decp, sc = m.groups()
        sign = _normalize_sign(s1)
        base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
        mult, canon_scale = _scale_mult(sc)
        val = sign * base * mult
        curr = table_currency or ("USD" if _FINANCE_CURRENCY_CTX_RE.search(ctx_full) else None)
        vfmt = "currency" if curr else "number"
        _add_candidate((m.start(), m.end()), m.group(0), val, curr or "number", vfmt, scale=canon_scale, currency=curr)

    # 11. Bare numbers inside table cells (e.g. `42.5` under `($ in millions)` or numeric col)
    if is_table_cell and not admissible:
        m_tbl = _BARE_TABLE_NUM_RE.match(text)
        if m_tbl:
            s1, intp, decp = m_tbl.groups()
            sign = _normalize_sign(s1)
            base = float(intp.replace(",", "") + (f".{decp}" if decp else ""))
            mult, canon_scale = _scale_mult(table_scale)
            val = sign * base * mult
            curr = table_currency
            vfmt = "currency" if curr else "number"
            _add_candidate((m_tbl.start(), m_tbl.end()), text.strip(), val, curr or "number", vfmt, scale=canon_scale, currency=curr)

    # 12. Spoken word numbers ("fifteen million", "minus four point three million")
    if not is_table_cell:
        for sw in _extract_spoken_word_numbers(text, used_spans):
            span = sw["span"]
            reason = _check_exclusion_reason(
                text, span, sw["raw_text"], sw["value"], sw["unit"], sw["value_format"],
                is_table_cell=False, source=source, context_text=ctx_full,
            )
            if reason is not None:
                _record_rejected(sw["raw_text"], reason, span, val=sw["value"])
                continue
            admissible.append({
                "span": span,
                "raw_text": sw["raw_text"].strip(),
                "display_text": sw["display_text"],
                "value": float(sw["value"]),
                "unit": sw["unit"],
                "scale": sw["scale"],
                "value_format": sw["value_format"],
                "currency": sw["currency"],
                "polarity_dir": infer_polarity_dir(ctx_full, sw["unit"], sw["value_format"]),
                "entity": _extract_entity_from_context(ctx_full, span[0], span[1]),
                "period": _extract_period(ctx_full),
                "basis": _normalize_basis(ctx_full),
                "accounting_basis": _normalize_accounting_basis(ctx_full),
            })

    return admissible, rejected


# ==============================================================================
# ASR-Matched Caption Removal & Deterministic `frame_kind` Classifier
# ==============================================================================

def _word_set(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 2}


def _collect_asr_tokens_for_shot(
    shot: dict[str, Any],
    transcript: list[dict[str, Any]],
) -> set[str]:
    t_s = parse_video_clock(shot.get("t_s", shot.get("start_s", 0.0)))
    lo = t_s - 3.5
    hi = t_s + 3.5
    toks: set[str] = set()
    for seg in transcript:
        st = parse_video_clock(seg.get("t_s", seg.get("t", seg.get("start_s", 0.0))))
        en = parse_video_clock(seg.get("end_s", st + 3.0))
        if en >= lo and st <= hi:
            toks |= _word_set(str(seg.get("text") or ""))
    return toks


def clean_shot_ocr_lines(
    shot: dict[str, Any],
    transcript: list[dict[str, Any]] | None = None,
    region_map: dict[str, Any] | None = None,
    *,
    min_conf: float = 0.0,
) -> list[dict[str, Any]]:
    """Filter ASR-matched burned-in captions & low-confidence lines from `shot['ocr_lines']`."""
    raw_lines = shot.get("ocr_lines") or []
    if not raw_lines:
        return []
    asr_toks = _collect_asr_tokens_for_shot(shot, transcript or [])
    cap_band = (region_map or {}).get("captions_band")

    cleaned: list[dict[str, Any]] = []
    for line in raw_lines:
        if not isinstance(line, dict):
            continue
        txt = str(line.get("t") or "").strip()
        if not txt:
            continue
        conf = float(line.get("conf", 1.0) if line.get("conf") is not None else 1.0)
        if conf < min_conf:
            continue
        x = float(line.get("x", 0.0) or 0.0)
        y = float(line.get("y", 0.0) or 0.0)
        w = float(line.get("w", 0.0) or 0.0)
        h = float(line.get("h", 0.0) or 0.0)

        # ASR-matched caption removal (any y position — catches bottom & 9:16 center captions)
        line_toks = _word_set(txt)
        is_caption = False
        if asr_toks and len(line_toks) >= 3:
            inter = len(line_toks & asr_toks)
            union = len(line_toks | asr_toks)
            jaccard = inter / max(1, union)
            containment = inter / max(1, len(line_toks))
            if jaccard >= 0.50 or (len(line_toks) >= 4 and containment >= 0.72):
                is_caption = True
        if not is_caption and isinstance(cap_band, dict):
            cy0 = float(cap_band.get("y_min", cap_band.get("y0", -1.0)))
            cy1 = float(cap_band.get("y_max", cap_band.get("y1", -1.0)))
            yc = y + h * 0.5
            if 0.0 <= cy0 <= yc <= cy1 <= 1.0:
                if not asr_toks or (line_toks and len(line_toks & asr_toks) / max(1, len(line_toks)) >= 0.35):
                    is_caption = True
        if is_caption:
            continue

        cleaned.append({"t": txt, "x": x, "y": y, "w": w, "h": h, "conf": conf})
    return cleaned


def _line_has_number(txt: str) -> bool:
    return bool(re.search(r"\d", txt or ""))


def _cluster_rows_and_cols(
    lines: list[dict[str, Any]],
    y_tol: float = 0.025,
    x_tol: float = 0.035,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, float]], float]:
    """Cluster OCR boxes into 2D table rows (`y`-center ±0.025) and columns (`x`-edge/center ±0.035)."""
    if not lines:
        return [], [], 0.0

    # 1. Cluster by y-center
    sorted_y = sorted(lines, key=lambda ln: ln["y"] + ln["h"] * 0.5)
    rows: list[list[dict[str, Any]]] = []
    row_ycs: list[float] = []
    for ln in sorted_y:
        yc = ln["y"] + ln["h"] * 0.5
        if rows and abs(yc - row_ycs[-1]) <= y_tol:
            rows[-1].append(ln)
            row_ycs[-1] = sum(item["y"] + item["h"] * 0.5 for item in rows[-1]) / len(rows[-1])
        else:
            rows.append([ln])
            row_ycs.append(yc)

    for row in rows:
        row.sort(key=lambda ln: ln["x"])

    # 2. Cluster columns from multi-cell rows
    multi_rows = [r for r in rows if len(r) >= 2]
    if not multi_rows:
        return rows, [], 0.0

    # Seed column clusters from all cells in multi-cell rows
    all_cells = [c for r in multi_rows for c in r]
    all_cells.sort(key=lambda c: c["x"])
    cols: list[dict[str, Any]] = []
    for cell in all_cells:
        cx = cell["x"]
        cxc = cell["x"] + cell["w"] * 0.5
        cxr = cell["x"] + cell["w"]
        best_idx = -1
        best_dist = 999.0
        for ci, col in enumerate(cols):
            dist = min(abs(cx - col["x"]), abs(cxc - col["xc"]), abs(cxr - col["xr"]))
            # Also allow horizontal interval overlap >= 40%
            ov = min(cxr, col["xr"]) - max(cx, col["x"])
            min_w = max(1e-4, min(cell["w"], col["xr"] - col["x"]))
            if dist <= x_tol or (ov / min_w >= 0.40 and dist <= x_tol * 2.0):
                if dist < best_dist:
                    best_dist = dist
                    best_idx = ci
        if best_idx >= 0:
            col = cols[best_idx]
            col["cells"].append(cell)
            col["x"] = sum(c["x"] for c in col["cells"]) / len(col["cells"])
            col["xc"] = sum(c["x"] + c["w"] * 0.5 for c in col["cells"]) / len(col["cells"])
            col["xr"] = sum(c["x"] + c["w"] for c in col["cells"]) / len(col["cells"])
        else:
            cols.append({"x": cx, "xc": cxc, "xr": cxr, "cells": [cell]})

    cols.sort(key=lambda c: c["x"])

    # Compute grid alignment score: fraction of cells in multi-cell rows belonging to cols with >=2 rows
    aligned_cells = sum(len(c["cells"]) for c in cols if len(c["cells"]) >= 2)
    grid_alignment = aligned_cells / max(1, len(all_cells))
    col_meta = [{"x": c["x"], "xc": c["xc"], "xr": c["xr"], "count": len(c["cells"])} for c in cols]
    return rows, col_meta, grid_alignment


def _detect_axis_alignment(lines: list[dict[str, Any]]) -> bool:
    """Detect chart y-axis or x-axis tick alignment (`std <= 0.025`, span >= 0.25)."""
    if len(lines) < 3:
        return False

    # Check vertical axis ticks (numeric labels aligned on x or x+w with vertical span >= 0.25)
    num_lines = [ln for ln in lines if _line_has_number(ln["t"])]
    if len(num_lines) >= 3:
        for coord_fn in (lambda ln: ln["x"], lambda ln: ln["x"] + ln["w"]):
            sorted_x = sorted(num_lines, key=coord_fn)
            for i in range(len(sorted_x)):
                anchor = coord_fn(sorted_x[i])
                grp = [ln for ln in sorted_x if abs(coord_fn(ln) - anchor) <= 0.045]
                if len(grp) >= 3:
                    xs = [coord_fn(ln) for ln in grp]
                    ys = [ln["y"] + ln["h"] * 0.5 for ln in grp]
                    if (statistics.pstdev(xs) <= 0.025) and (max(ys) - min(ys) >= 0.25):
                        return True

    # Check horizontal axis ticks (labels aligned on y-center with horizontal span >= 0.25)
    sorted_y = sorted(lines, key=lambda ln: ln["y"] + ln["h"] * 0.5)
    for i in range(len(sorted_y)):
        ay = sorted_y[i]["y"] + sorted_y[i]["h"] * 0.5
        grp = [ln for ln in sorted_y if abs((ln["y"] + ln["h"] * 0.5) - ay) <= 0.045]
        if len(grp) >= 3:
            ys = [ln["y"] + ln["h"] * 0.5 for ln in grp]
            xs = [ln["x"] + ln["w"] * 0.5 for ln in grp]
            if (statistics.pstdev(ys) <= 0.025) and (max(xs) - min(xs) >= 0.25) and len(num_lines) >= 3:
                return True

    return False


def _compute_edge_frac(lines: list[dict[str, Any]], region_map: dict[str, Any] | None = None) -> float:
    num_lines = [ln for ln in lines if _line_has_number(ln["t"])]
    if not num_lines:
        return 0.0
    hud_tiles = set()
    for t in (region_map or {}).get("hud_tiles") or []:
        if isinstance(t, (list, tuple)) and len(t) == 2:
            hud_tiles.add((int(t[0]), int(t[1])))

    on_edge = 0
    for ln in num_lines:
        x, y, w, h = ln["x"], ln["y"], ln["w"], ln["h"]
        xc, yc = x + w * 0.5, y + h * 0.5
        tx, ty = min(3, max(0, int(xc * 4))), min(3, max(0, int(yc * 4)))
        if (
            x <= 0.22
            or (x + w) >= 0.78
            or y <= 0.18
            or (y + h) >= 0.82
            or (tx, ty) in hud_tiles
        ):
            on_edge += 1
    return on_edge / len(num_lines)


def classify_frame_kind(
    shot: dict[str, Any],
    cleaned_ocr: list[dict[str, Any]] | None = None,
    region_map: dict[str, Any] | None = None,
) -> str:
    """Deterministic `frame_kind` classifier (<0.5 ms/shot, 0 LLM calls).

    Priority: `frame_chart > frame_table > frame_overlay > frame_stat_card > frame_ocr > none`.
    Talking-head demotion: if `face_area >= 0.14` and `edge_frac < 0.75`, caps at `frame_ocr`.
    """
    lines = cleaned_ocr if cleaned_ocr is not None else clean_shot_ocr_lines(shot, region_map=region_map)
    if not lines:
        existing = str(shot.get("frame_kind") or "none")
        return existing if existing in FRAME_KIND_PRIORITY else "none"

    n_lines = len(lines)
    num_lines = [ln for ln in lines if _line_has_number(ln["t"])]
    n_num = len(num_lines)
    if n_num == 0:
        return "none"

    flat_frac = float(shot.get("flat_frac", 0.0) or 0.0)
    faces = shot.get("faces") or []
    face_area = sum(
        max(0.0, float(f.get("w", 0.0) or 0.0)) * max(0.0, float(f.get("h", 0.0) or 0.0))
        for f in faces
        if isinstance(f, dict)
    )
    edge_frac = _compute_edge_frac(lines, region_map=region_map)

    rows, col_meta, grid_alignment = _cluster_rows_and_cols(lines)
    multi_rows = [r for r in rows if len(r) >= 2]

    # Count columns with >=2 numeric cells
    num_cols = 0
    if col_meta and multi_rows:
        col_num_counts = [0] * len(col_meta)
        for r in multi_rows:
            for cell in r:
                if not _line_has_number(cell["t"]):
                    continue
                cx, cxc, cxr = cell["x"], cell["x"] + cell["w"] * 0.5, cell["x"] + cell["w"]
                ci = min(
                    range(len(col_meta)),
                    key=lambda idx: min(
                        abs(cx - col_meta[idx]["x"]),
                        abs(cxc - col_meta[idx]["xc"]),
                        abs(cxr - col_meta[idx]["xr"]),
                    ),
                )
                col_num_counts[ci] += 1
        num_cols = sum(1 for c in col_num_counts if c >= 2)

    is_table = (
        n_num >= 4
        and n_lines >= 6
        and len(multi_rows) >= 3
        and num_cols >= 2
        and grid_alignment >= 0.55
    )

    # Chart check: axis-tick alignment on flat background (not a multi-col data table unless explicit axis)
    has_axis = _detect_axis_alignment(lines)
    # Distinguish table vs chart: a dense grid with >=3 multi-cell rows & >=2 numeric columns without
    # a dedicated monotonic axis column is a table; otherwise chart takes priority
    is_chart = n_num >= 3 and flat_frac >= 0.45 and has_axis and not is_table

    # Also allow explicit chart hint from axis-like ticks + bars when flat_frac >= 0.45
    if not is_chart and not is_table and n_num >= 3 and flat_frac >= 0.45 and shot.get("frame_kind") == "frame_chart":
        is_chart = True

    is_overlay = n_num >= 1 and flat_frac < 0.45 and edge_frac >= 0.75
    max_num_h = max((ln["h"] for ln in num_lines), default=0.0)
    is_stat_card = n_num >= 1 and n_lines <= 6 and flat_frac >= 0.45 and max_num_h >= 0.07

    if is_chart:
        kind = "frame_chart"
    elif is_table:
        kind = "frame_table"
    elif is_overlay:
        kind = "frame_overlay"
    elif is_stat_card:
        kind = "frame_stat_card"
    else:
        kind = "frame_ocr"

    # Talking-head demotion: face_area >= 0.14 AND edge_frac < 0.75 caps at frame_ocr
    if face_area >= 0.14 and edge_frac < 0.75 and FRAME_KIND_PRIORITY[kind] < FRAME_KIND_PRIORITY["frame_ocr"]:
        kind = "frame_ocr"

    return kind


# ==============================================================================
# 2D Table Reconstructor
# ==============================================================================

def _infer_table_banner_meta(rows: list[list[dict[str, Any]]]) -> tuple[str | None, str | None, str | None]:
    """Scan top banner/title lines (above the table grid) for currency, scale, accounting_basis."""
    banner_texts: list[str] = []
    for r in rows[:3]:
        if len(r) == 1:
            banner_texts.append(r[0]["t"])
        else:
            break
    banner = " ".join(banner_texts)
    curr: str | None = None
    scale: str | None = None
    if re.search(r"[$]|USD|dollars?", banner, re.I):
        curr = "USD"
    elif re.search(r"[€]|EUR|euros?", banner, re.I):
        curr = "EUR"
    elif re.search(r"[£]|GBP|pounds?", banner, re.I):
        curr = "GBP"
    m_sc = re.search(r"\b(in\s+millions?|millions?|\$M|in\s+billions?|billions?|\$B|in\s+thousands?|thousands?|\$K)\b", banner, re.I)
    if m_sc:
        tok = m_sc.group(1).lower()
        if "billion" in tok or "$b" in tok:
            scale = "B"
        elif "million" in tok or "$m" in tok:
            scale = "M"
        elif "thousand" in tok or "$k" in tok:
            scale = "K"
    acct = _normalize_accounting_basis(banner)
    return curr, scale, acct


def reconstruct_table_facts(
    shot: dict[str, Any],
    cleaned_ocr: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstruct `(entity, period, value, unit)` facts from a `frame_table` shot."""
    eligible = [ln for ln in cleaned_ocr if ln["conf"] >= OCR_CONF_MIN]
    rows, col_meta, _ = _cluster_rows_and_cols(eligible)
    if not col_meta:
        return [], []

    table_curr, table_scale, table_acct = _infer_table_banner_meta(rows)
    multi_rows = [r for r in rows if len(r) >= 2]
    if len(multi_rows) < 3:
        return [], []

    def _assign_col(cell: dict[str, Any]) -> int:
        cx, cxc, cxr = cell["x"], cell["x"] + cell["w"] * 0.5, cell["x"] + cell["w"]
        return min(
            range(len(col_meta)),
            key=lambda idx: min(
                abs(cx - col_meta[idx]["x"]),
                abs(cxc - col_meta[idx]["xc"]),
                abs(cxr - col_meta[idx]["xr"]),
            ),
        )

    # Map each multi-cell row into `col_idx -> cell`
    grid: list[dict[int, dict[str, Any]]] = []
    for r in multi_rows:
        row_map: dict[int, dict[str, Any]] = {}
        for cell in r:
            ci = _assign_col(cell)
            if ci in row_map:
                # Merge horizontally adjacent fragments in same cell
                prev = row_map[ci]
                row_map[ci] = {
                    "t": f"{prev['t']} {cell['t']}".strip(),
                    "x": min(prev["x"], cell["x"]),
                    "y": min(prev["y"], cell["y"]),
                    "w": max(prev["x"] + prev["w"], cell["x"] + cell["w"]) - min(prev["x"], cell["x"]),
                    "h": max(prev["y"] + prev["h"], cell["y"] + cell["h"]) - min(prev["y"], cell["y"]),
                    "conf": min(prev["conf"], cell["conf"]),
                }
            else:
                row_map[ci] = cell
        grid.append(row_map)

    # Identify header row: first row whose cells are predominantly text/periods (not currency/percent data)
    header_idx = 0
    for ri, rmap in enumerate(grid[:2]):
        data_like = sum(
            1
            for c in rmap.values()
            if re.search(r"[$€£¥%]|^\s*[+\-−(]?\d+(?:[.,]\d+)?[KMBT]?\s*\)?\s*$", c["t"], re.I)
        )
        if data_like <= max(0, len(rmap) // 3):
            header_idx = ri
            break
    header_map = grid[header_idx]
    data_rows = grid[header_idx + 1 :]

    # Identify label column (leftmost column that is predominantly non-numeric in data_rows)
    label_col = 0
    for ci in range(len(col_meta)):
        col_cells = [rmap[ci]["t"] for rmap in data_rows if ci in rmap]
        if not col_cells:
            continue
        non_num = sum(1 for t in col_cells if not re.match(r"^\s*[+\-−($€£¥]?\d", t))
        if non_num >= len(col_cells) * 0.6:
            label_col = ci
            break

    extracted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for rmap in data_rows:
        entity_cell = rmap.get(label_col)
        entity_raw = entity_cell["t"].strip() if entity_cell else None
        for ci, cell in sorted(rmap.items()):
            if ci == label_col:
                continue
            col_hdr = header_map[ci]["t"].strip() if ci in header_map else ""
            ctx = f"{entity_raw or ''} {col_hdr} {cell['t']}".strip()
            # Check column-level basis / period / accounting_basis
            col_basis = _normalize_basis(col_hdr) or _normalize_basis(entity_raw or "")
            col_acct = _normalize_accounting_basis(col_hdr) or _normalize_accounting_basis(entity_raw or "") or table_acct
            col_period = _extract_period(col_hdr) or (col_hdr if col_hdr and not col_basis else None)

            # Determine if cell is percentage or currency based on entity/header/cell
            cell_curr = table_curr
            cell_scale = table_scale
            if "%" in cell["t"] or (col_hdr and "%" in col_hdr) or (entity_raw and re.search(r"margin|rate|growth|share|%", entity_raw, re.I)):
                cell_curr = None
                cell_scale = None

            adm, rej = extract_numeric_mentions(
                cell["t"],
                is_table_cell=True,
                table_currency=cell_curr,
                table_scale=cell_scale,
                context_text=ctx,
            )
            for rj in rej:
                rj["source"] = "visual_table"
                rj["shot_id"] = str(shot.get("shot_id") or "")
                rj["t_s"] = parse_video_clock(shot.get("t_s", 0.0))
                rejected.append(rj)

            for m in adm:
                m["entity"] = entity_raw or m.get("entity")
                m["period"] = col_period or m.get("period")
                m["basis"] = col_basis or m.get("basis")
                m["accounting_basis"] = col_acct or m.get("accounting_basis")
                m["polarity_dir"] = infer_polarity_dir(ctx, m["unit"], m["value_format"])
                m["bbox"] = [round(cell["x"], 4), round(cell["y"], 4), round(cell["w"], 4), round(cell["h"], 4)]
                m["ocr_conf"] = round(float(cell["conf"]), 3)
                extracted.append(m)

    return extracted, rejected


# ==============================================================================
# Hard Value-Match Gate & OCR<->ASR Merge (ASR Primary on Conflict!)
# ==============================================================================

def _values_match(a: float, b: float, tol: float = VALUE_REL_TOL) -> bool:
    """Sign-preserving ±1% numeric equality check."""
    if a == 0.0 and b == 0.0:
        return True
    if (a < 0) != (b < 0):
        return False
    denom = max(abs(a), abs(b), 1e-12)
    return abs(a - b) / denom <= tol


def _shot_contains_value(
    target_val: float,
    cleaned_ocr: list[dict[str, Any]],
    *,
    table_currency: str | None = None,
    table_scale: str | None = None,
) -> bool:
    """Hard Value-Match Gate: True iff `target_val` (±1%, same sign) exists in `cleaned_ocr` (`conf >= 0.55`)."""
    for ln in cleaned_ocr:
        if ln["conf"] < OCR_CONF_MIN:
            continue
        adm, _ = extract_numeric_mentions(
            ln["t"],
            is_table_cell=True,
            table_currency=table_currency,
            table_scale=table_scale,
            context_text=ln["t"],
        )
        for m in adm:
            if _values_match(m["value"], target_val):
                return True
    return False


def _entity_tokens(s: str | None) -> set[str]:
    if not s:
        return set()
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 2 and w not in _STOPWORDS}


def _units_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ua = (a.get("unit") or "").lower()
    ub = (b.get("unit") or "").lower()
    if ua == ub:
        return True
    fa = a.get("value_format")
    fb = b.get("value_format")
    if fa == fb and fa in ("currency", "percent", "duration_mmss_ms", "rank_ordinal", "bpm"):
        return True
    # Allow spoken "fifteen million" (unit="number", currency=None) to match visual "$50M" (unit="USD") when scale matches
    if {ua, ub} <= {"usd", "number"} and (a.get("scale") or b.get("scale")):
        return True
    return False


def _in_skip_span(t_s: float, skips: list[dict[str, Any]], ad_ranges: list[tuple[float, float]]) -> bool:
    for sk in skips or []:
        if not isinstance(sk, dict):
            continue
        s = parse_video_clock(sk.get("start_s", 0.0))
        e = parse_video_clock(sk.get("end_s", 0.0))
        if s <= t_s <= e:
            return True
    for s, e in ad_ranges:
        if s <= t_s <= e:
            return True
    return False


def _entity_similarity(vis: dict[str, Any], spk: dict[str, Any]) -> float:
    vt = _entity_tokens(vis.get("entity")) | _entity_tokens(vis.get("period")) | _entity_tokens(vis.get("_line_ctx"))
    st = _entity_tokens(spk.get("entity")) | _entity_tokens(spk.get("period")) | _entity_tokens(spk.get("_seg_ctx"))
    if not vt or not st:
        return 0.0
    inter = vt & st
    if not inter:
        return 0.0
    return len(inter) / max(1, min(len(vt), len(st)))


# ==============================================================================
# Video Anatomy & Tiers
# ==============================================================================

def _build_video_anatomy(
    chapters: list[dict[str, Any]],
    skips: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    video: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic chapter time-share breakdown (excluding ads & skip overlaps) for honest T0 mode."""
    skip_spans: list[tuple[float, float]] = []
    for sk in skips or []:
        if isinstance(sk, dict):
            s = parse_video_clock(sk.get("start_s", 0.0))
            e = parse_video_clock(sk.get("end_s", 0.0))
            if e > s:
                skip_spans.append((s, e))

    def _skip_overlap(s: float, e: float) -> float:
        ov = 0.0
        for ss, se in skip_spans:
            lo, hi = max(s, ss), min(e, se)
            if hi > lo:
                ov += hi - lo
        return ov

    entries: list[dict[str, Any]] = []
    for idx, ch in enumerate(chapters or [], start=1):
        if not isinstance(ch, dict):
            continue
        if ch.get("is_ad") is True or ch.get("selected") is False:
            continue
        title = str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}").strip()
        s = parse_video_clock(ch.get("start_s", 0.0))
        e = parse_video_clock(ch.get("end_s", s))
        dur = max(0.0, (e - s) - _skip_overlap(s, e))
        if dur <= 0.0 and e <= s:
            continue
        entries.append({
            "chapter": title,
            "start_s": round(s, 1),
            "end_s": round(e, 1),
            "duration_s": round(dur, 1),
            "share_pct": 0.0,
        })

    if not entries:
        dur_total = 0.0
        if isinstance(video, dict) and video.get("duration_s"):
            dur_total = parse_video_clock(video.get("duration_s"))
        elif transcript:
            dur_total = max(
                parse_video_clock(seg.get("end_s", seg.get("t_s", seg.get("t", 0.0))))
                for seg in transcript
                if isinstance(seg, dict)
            )
        if dur_total > 0:
            entries.append({
                "chapter": str((video or {}).get("name") or "Full Video"),
                "start_s": 0.0,
                "end_s": round(dur_total, 1),
                "duration_s": round(max(0.0, dur_total - _skip_overlap(0.0, dur_total)), 1),
                "share_pct": 100.0,
            })
        return entries

    total_dur = sum(item["duration_s"] for item in entries)
    if total_dur > 0:
        for item in entries:
            item["share_pct"] = round(100.0 * item["duration_s"] / total_dur, 1)
    return entries


def _compute_tier_and_groups(facts: list[dict[str, Any]]) -> tuple[str, int]:
    """Compute `tier` (`T0` / `T1` / `T2`) and `comparable_groups`."""
    if not facts or len(facts) < 2:
        return "T0", 0

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for f in facts:
        key = (
            str(f.get("unit") or "").lower(),
            str(f.get("value_format") or "number"),
            str(f.get("accounting_basis") or ""),
        )
        groups.setdefault(key, []).append(f)

    series_3plus = 0
    comparable_facts_total = 0
    for grp in groups.values():
        if len(grp) >= 3:
            series_3plus += 1
        if len(grp) >= 2:
            comparable_facts_total += len(grp)

    if series_3plus >= 1 and comparable_facts_total >= 4:
        return "T2", series_3plus
    if comparable_facts_total == 0 and len(facts) < 5:
        return "T0", series_3plus
    return "T1", series_3plus


# ==============================================================================
# Main Entrypoints: `build_ledger` & `build_ledger_from_session`
# ==============================================================================

def build_ledger(
    shots: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    skips: list[dict[str, Any]] | None = None,
    region_map: dict[str, Any] | None = None,
    *,
    out_path: Path | str | None = None,
    video: dict[str, Any] | None = None,
    asr_primary_on_conflict: bool = True,
) -> dict[str, Any]:
    """Deterministically build the LedgerV2 truth table (0 LLM calls).

    When OCR and ASR report conflicting values for the same entity/unit within
    `[-15s, +10s]`, `asr_primary_on_conflict=True` (default user override) sets:
      - `primary_value_source = "spoken"`, `value = spoken_value`
      - `primary_jump_source = "visual"`
      - `conflict = {"flag": True, "visual_value": ..., "spoken_value": ...,
                     "visual_text": ..., "spoken_text": ...}`
    """
    skips = list(skips or [])
    shots = list(shots or [])
    transcript = list(transcript or [])
    chapters = list(chapters or [])

    ad_ranges: list[tuple[float, float]] = []
    for ch in chapters:
        if isinstance(ch, dict) and ch.get("is_ad") is True:
            ad_ranges.append((parse_video_clock(ch.get("start_s", 0.0)), parse_video_clock(ch.get("end_s", 0.0))))

    rejected_facts: list[dict[str, Any]] = []
    visual_candidates: list[dict[str, Any]] = []
    shot_meta_map: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Step 1: Classify each shot (`frame_kind`) and mine visual OCR facts
    # ------------------------------------------------------------------
    for s_idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        shot_id = str(shot.get("shot_id") or f"S{s_idx + 1:03d}")
        t_s = parse_video_clock(shot.get("t_s", shot.get("start_s", 0.0)))
        start_s = parse_video_clock(shot.get("start_s", t_s))
        end_s = parse_video_clock(shot.get("end_s", max(t_s, start_s)))
        thumb = shot.get("thumb_rel") or shot.get("frame_rel") or None

        cleaned = clean_shot_ocr_lines(shot, transcript=transcript, region_map=region_map, min_conf=0.0)
        fkind = classify_frame_kind(shot, cleaned_ocr=cleaned, region_map=region_map)
        shot_meta_map[shot_id] = {
            "shot": shot,
            "shot_id": shot_id,
            "t_s": t_s,
            "start_s": start_s,
            "end_s": end_s,
            "frame_kind": fkind,
            "thumb": thumb,
            "cleaned_ocr": cleaned,
        }

        if _in_skip_span(t_s, skips, ad_ranges):
            for ln in cleaned:
                if _line_has_number(ln["t"]) or _SPONSOR_KW_RE.search(ln["t"]):
                    rejected_facts.append({
                        "raw_text": ln["t"],
                        "value": None,
                        "reject_reason": "sponsor_skip",
                        "source": "visual",
                        "shot_id": shot_id,
                        "t_s": t_s,
                    })
            continue

        if fkind == "none":
            continue

        # Check banner metadata for table/chart
        rows_tmp, _, _ = _cluster_rows_and_cols([ln for ln in cleaned if ln["conf"] >= OCR_CONF_MIN])
        tbl_curr, tbl_scale, tbl_acct = _infer_table_banner_meta(rows_tmp)
        shot_meta_map[shot_id]["table_currency"] = tbl_curr
        shot_meta_map[shot_id]["table_scale"] = tbl_scale

        # If `frame_table`, run 2D Table Reconstructor!
        if fkind == "frame_table":
            tbl_facts, tbl_rej = reconstruct_table_facts(shot, cleaned)
            rejected_facts.extend(tbl_rej)
            for mf in tbl_facts:
                mf["_shot_id"] = shot_id
                mf["_t_s"] = t_s
                mf["_start_s"] = start_s
                mf["_end_s"] = end_s
                mf["_frame_kind"] = fkind
                mf["_thumb"] = thumb
                mf["_line_ctx"] = f"{mf.get('entity') or ''} {mf.get('period') or ''} {mf.get('raw_text') or ''}"
                mf["_visual_anchor"] = {
                    "t_s": t_s,
                    "shot_id": shot_id,
                    "frame_kind": fkind,
                    "bbox": mf["bbox"],
                    "thumb": thumb,
                    "ocr_conf": mf["ocr_conf"],
                }
                visual_candidates.append(mf)
            continue

        # Non-table visual shots: extract from each OCR line with conf >= 0.55
        shot_ctx = " ".join(ln["t"] for ln in cleaned[:6])
        for ln in cleaned:
            if ln["conf"] < OCR_CONF_MIN:
                continue
            if _SPONSOR_KW_RE.search(ln["t"]):
                rejected_facts.append({
                    "raw_text": ln["t"],
                    "value": None,
                    "reject_reason": "sponsor_skip",
                    "source": "visual",
                    "shot_id": shot_id,
                    "t_s": t_s,
                })
                continue
            adm, rej = extract_numeric_mentions(
                ln["t"],
                is_table_cell=False,
                table_currency=tbl_curr,
                table_scale=tbl_scale,
                context_text=f"{ln['t']} | {shot_ctx}",
                source="visual",
            )
            for rj in rej:
                rj["source"] = "visual"
                rj["shot_id"] = shot_id
                rj["t_s"] = t_s
                rejected_facts.append(rj)
            for mf in adm:
                if not mf.get("accounting_basis") and tbl_acct:
                    mf["accounting_basis"] = tbl_acct
                mf["bbox"] = [round(ln["x"], 4), round(ln["y"], 4), round(ln["w"], 4), round(ln["h"], 4)]
                mf["ocr_conf"] = round(float(ln["conf"]), 3)
                mf["_shot_id"] = shot_id
                mf["_t_s"] = t_s
                mf["_start_s"] = start_s
                mf["_end_s"] = end_s
                mf["_frame_kind"] = fkind
                mf["_thumb"] = thumb
                mf["_line_ctx"] = f"{ln['t']} {shot_ctx}"
                mf["_visual_anchor"] = {
                    "t_s": t_s,
                    "shot_id": shot_id,
                    "frame_kind": fkind,
                    "bbox": mf["bbox"],
                    "thumb": thumb,
                    "ocr_conf": mf["ocr_conf"],
                }
                visual_candidates.append(mf)

    # ------------------------------------------------------------------
    # Step 2: Mine ASR transcript facts (with skip & admissibility gate)
    # ------------------------------------------------------------------
    spoken_candidates: list[dict[str, Any]] = []
    for seg in transcript:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        t_s = parse_video_clock(seg.get("t_s", seg.get("t", seg.get("start_s", 0.0))))
        speaker = seg.get("speaker")

        if _in_skip_span(t_s, skips, ad_ranges) or _SPONSOR_KW_RE.search(text):
            if _line_has_number(text) or _VAGUE_MAGNITUDE_RE.search(text):
                rejected_facts.append({
                    "raw_text": text[:160],
                    "value": None,
                    "reject_reason": "sponsor_skip",
                    "source": "spoken",
                    "t_s": t_s,
                })
            continue

        adm, rej = extract_numeric_mentions(text, is_table_cell=False, context_text=text, source="spoken")
        for rj in rej:
            rj["source"] = "spoken"
            rj["t_s"] = t_s
            rejected_facts.append(rj)
        for mf in adm:
            mf["_t_s"] = t_s
            mf["_seg_ctx"] = text
            mf["_spoken_anchor"] = {
                "t_s": t_s,
                "quote": text[:200],
                "speaker": str(speaker) if speaker else None,
            }
            spoken_candidates.append(mf)

    # ------------------------------------------------------------------
    # Step 3: OCR <-> ASR Merge within [shot.start - 15s, shot.end + 10s]
    # ------------------------------------------------------------------
    matched_vis_indices: set[int] = set()
    matched_spk_indices: set[int] = set()
    merged_records: list[dict[str, Any]] = []

    # Pass A: Exact / ±1% agreement matches first (prefer highest entity sim, then best frame_kind)
    for si, spk in enumerate(spoken_candidates):
        st = spk["_t_s"]
        best_vi = -1
        best_key: tuple[float, float, float] | None = None
        for vi, vis in enumerate(visual_candidates):
            if vi in matched_vis_indices:
                continue
            if not (vis["_start_s"] - 15.0 <= st <= vis["_end_s"] + 10.0):
                continue
            if not _units_compatible(vis, spk):
                continue
            if not _values_match(vis["value"], spk["value"]):
                continue
            sim = _entity_similarity(vis, spk)
            prio = FRAME_KIND_PRIORITY.get(vis["_frame_kind"], 99.0)
            dt = abs(vis["_t_s"] - st)
            key = (-sim, prio, dt)
            if best_key is None or key < best_key:
                best_key = key
                best_vi = vi

        if best_vi >= 0:
            vis = visual_candidates[best_vi]
            matched_vis_indices.add(best_vi)
            matched_spk_indices.add(si)
            # Both agree within ±1%: attach dual anchors; visual frame is primary jump
            merged_records.append({
                "raw_text": vis["raw_text"],
                "display_text": vis["display_text"],
                "value": vis["value"],
                "unit": vis["unit"] if vis["unit"] != "number" else spk["unit"],
                "scale": vis["scale"] or spk["scale"],
                "value_format": vis["value_format"] if vis["value_format"] != "number" else spk["value_format"],
                "polarity_dir": vis["polarity_dir"] if vis["polarity_dir"] != "neutral" else spk["polarity_dir"],
                "entity": vis["entity"] or spk["entity"],
                "period": vis["period"] or spk["period"],
                "basis": vis["basis"] or spk["basis"],
                "accounting_basis": vis["accounting_basis"] or spk["accounting_basis"],
                "currency": vis["currency"] or spk["currency"],
                "anchors": {
                    "visual": vis["_visual_anchor"],
                    "spoken": spk["_spoken_anchor"],
                },
                "primary_value_source": "visual",
                "primary_jump_source": "visual",
                "conflict": {
                    "flag": False,
                    "visual_value": None,
                    "spoken_value": None,
                    "visual_text": None,
                    "spoken_text": None,
                },
                "_visual_verify_value": vis["value"],
            })

    # Pass B: Conflict detection (>1% apart or opposite sign, same entity/unit within [-15s, +10s])
    for si, spk in enumerate(spoken_candidates):
        if si in matched_spk_indices:
            continue
        st = spk["_t_s"]
        candidates_in_win: list[tuple[float, float, float, int]] = []
        for vi, vis in enumerate(visual_candidates):
            if vi in matched_vis_indices:
                continue
            if not (vis["_start_s"] - 15.0 <= st <= vis["_end_s"] + 10.0):
                continue
            if not _units_compatible(vis, spk):
                continue
            if _values_match(vis["value"], spk["value"]):
                continue
            sim = _entity_similarity(vis, spk)
            # Require entity/context overlap (or exact same period + unit) so unrelated metrics don't collide
            same_period = bool(vis.get("period") and spk.get("period") and vis["period"].lower() == spk["period"].lower())
            if sim > 0.0 or same_period:
                prio = FRAME_KIND_PRIORITY.get(vis["_frame_kind"], 99.0)
                dt = abs(vis["_t_s"] - st)
                candidates_in_win.append((-sim - (0.3 if same_period else 0.0), prio, dt, vi))

        if candidates_in_win:
            candidates_in_win.sort()
            best_vi = candidates_in_win[0][3]
            vis = visual_candidates[best_vi]
            matched_vis_indices.add(best_vi)
            matched_spk_indices.add(si)

            # Inherit currency/unit if spoken was e.g. "fifteen million" matching "$50M"
            resolved_unit = spk["unit"] if spk["unit"] != "number" else vis["unit"]
            resolved_curr = spk["currency"] or vis["currency"]
            resolved_fmt = spk["value_format"] if spk["value_format"] != "number" else vis["value_format"]
            spoken_disp = format_fact_display(
                spk["value"], resolved_unit, resolved_fmt, currency=resolved_curr, scale=spk["scale"], raw_fallback=spk["raw_text"]
            )
            visual_disp = vis["display_text"]

            if asr_primary_on_conflict:
                # CRITICAL USER OVERRIDE: ASR IS PRIMARY ON CONFLICT, VISUAL REMAINS PRIMARY JUMP!
                primary_val = spk["value"]
                primary_disp = spoken_disp
                primary_raw = spk["raw_text"]
                primary_val_src = "spoken"
            else:
                primary_val = vis["value"]
                primary_disp = visual_disp
                primary_raw = vis["raw_text"]
                primary_val_src = "visual"

            merged_records.append({
                "raw_text": primary_raw,
                "display_text": primary_disp,
                "value": primary_val,
                "unit": resolved_unit,
                "scale": spk["scale"] or vis["scale"],
                "value_format": resolved_fmt,
                "polarity_dir": vis["polarity_dir"] if vis["polarity_dir"] != "neutral" else spk["polarity_dir"],
                "entity": vis["entity"] or spk["entity"],
                "period": vis["period"] or spk["period"],
                "basis": vis["basis"] or spk["basis"],
                "accounting_basis": vis["accounting_basis"] or spk["accounting_basis"],
                "currency": resolved_curr,
                "anchors": {
                    "visual": vis["_visual_anchor"],
                    "spoken": spk["_spoken_anchor"],
                },
                "primary_value_source": primary_val_src,
                "primary_jump_source": "visual",
                "conflict": {
                    "flag": True,
                    "visual_value": vis["value"],
                    "spoken_value": spk["value"],
                    "visual_text": visual_disp,
                    "spoken_text": spoken_disp,
                },
                "_visual_verify_value": vis["value"],
            })

    # Pass C: Visual-only facts (tables, charts, overlays, stat cards not spoken aloud)
    for vi, vis in enumerate(visual_candidates):
        if vi in matched_vis_indices:
            continue
        merged_records.append({
            "raw_text": vis["raw_text"],
            "display_text": vis["display_text"],
            "value": vis["value"],
            "unit": vis["unit"],
            "scale": vis["scale"],
            "value_format": vis["value_format"],
            "polarity_dir": vis["polarity_dir"],
            "entity": vis["entity"],
            "period": vis["period"],
            "basis": vis["basis"],
            "accounting_basis": vis["accounting_basis"],
            "currency": vis["currency"],
            "anchors": {
                "visual": vis["_visual_anchor"],
                "spoken": None,
            },
            "primary_value_source": "visual",
            "primary_jump_source": "visual",
            "conflict": {
                "flag": False,
                "visual_value": None,
                "spoken_value": None,
                "visual_text": None,
                "spoken_text": None,
            },
            "_visual_verify_value": vis["value"],
        })

    # Pass D: Spoken-only facts
    for si, spk in enumerate(spoken_candidates):
        if si in matched_spk_indices:
            continue
        merged_records.append({
            "raw_text": spk["raw_text"],
            "display_text": spk["display_text"],
            "value": spk["value"],
            "unit": spk["unit"],
            "scale": spk["scale"],
            "value_format": spk["value_format"],
            "polarity_dir": spk["polarity_dir"],
            "entity": spk["entity"],
            "period": spk["period"],
            "basis": spk["basis"],
            "accounting_basis": spk["accounting_basis"],
            "currency": spk["currency"],
            "anchors": {
                "visual": None,
                "spoken": spk["_spoken_anchor"],
            },
            "primary_value_source": "spoken",
            "primary_jump_source": "spoken",
            "conflict": {
                "flag": False,
                "visual_value": None,
                "spoken_value": None,
                "visual_text": None,
                "spoken_text": None,
            },
            "_visual_verify_value": None,
        })

    # ------------------------------------------------------------------
    # Step 4: Hard Value-Match Gate & Deduplication
    # ------------------------------------------------------------------
    verified_records: list[dict[str, Any]] = []
    for rec in merged_records:
        vis_anchor = rec["anchors"].get("visual")
        if vis_anchor is not None:
            sid = vis_anchor.get("shot_id")
            smeta = shot_meta_map.get(str(sid))
            verify_val = rec.get("_visual_verify_value", rec["value"])
            if (
                smeta is None
                or float(vis_anchor.get("ocr_conf", 0.0)) < OCR_CONF_MIN
                or not _shot_contains_value(
                    float(verify_val),
                    smeta["cleaned_ocr"],
                    table_currency=smeta.get("table_currency"),
                    table_scale=smeta.get("table_scale"),
                )
            ):
                # Hard gate strips unverified visual anchor
                rec["anchors"]["visual"] = None
                if rec["anchors"].get("spoken") is not None:
                    rec["primary_jump_source"] = "spoken"
                    rec["primary_value_source"] = "spoken"
                else:
                    rejected_facts.append({
                        "raw_text": rec["raw_text"],
                        "value": rec["value"],
                        "reject_reason": "failed_hard_value_match_gate",
                        "source": "visual",
                        "shot_id": sid,
                    })
                    continue
        verified_records.append(rec)

    # Deduplicate identical (entity, period, unit, value ±1%) keeping best anchor priority
    def _record_rank(rec: dict[str, Any]) -> tuple[int, float, float]:
        has_conflict = 0 if rec["conflict"]["flag"] else 1
        vis = rec["anchors"].get("visual")
        prio = FRAME_KIND_PRIORITY.get(vis["frame_kind"], 5.0) if vis else 5.0
        t_s = vis["t_s"] if vis else (rec["anchors"]["spoken"]["t_s"] if rec["anchors"].get("spoken") else 0.0)
        return (has_conflict, prio, t_s)

    deduped: list[dict[str, Any]] = []
    for rec in sorted(verified_records, key=_record_rank):
        is_dup = False
        for existing in deduped:
            if (
                (existing.get("unit") or "").lower() == (rec.get("unit") or "").lower()
                and (existing.get("entity") or "").lower() == (rec.get("entity") or "").lower()
                and (existing.get("period") or "").lower() == (rec.get("period") or "").lower()
                and _values_match(existing["value"], rec["value"])
                and existing["conflict"]["flag"] == rec["conflict"]["flag"]
            ):
                # Preserve missing secondary anchor if available
                if existing["anchors"]["spoken"] is None and rec["anchors"]["spoken"] is not None:
                    existing["anchors"]["spoken"] = rec["anchors"]["spoken"]
                is_dup = True
                break
        if not is_dup:
            deduped.append(rec)

    # Sort chronologically by primary jump timestamp
    def _primary_t(rec: dict[str, Any]) -> float:
        src = rec["primary_jump_source"]
        anc = rec["anchors"].get(src) or rec["anchors"].get("visual") or rec["anchors"].get("spoken")
        return float(anc["t_s"]) if anc else 0.0

    deduped.sort(key=_primary_t)

    # Assign final F001.. IDs conforming strictly to `docs/schemas/ledger_v2.json`
    facts: list[dict[str, Any]] = []
    for idx, rec in enumerate(deduped, start=1):
        facts.append({
            "fact_id": f"F{idx:03d}",
            "raw_text": rec["raw_text"],
            "display_text": rec["display_text"],
            "value": rec["value"],
            "unit": rec["unit"],
            "scale": rec["scale"],
            "value_format": rec["value_format"],
            "polarity_dir": rec["polarity_dir"],
            "entity": rec["entity"],
            "period": rec["period"],
            "basis": rec["basis"],
            "accounting_basis": rec["accounting_basis"],
            "currency": rec["currency"],
            "admissible": True,
            "reject_reason": None,
            "anchors": rec["anchors"],
            "primary_value_source": rec["primary_value_source"],
            "primary_jump_source": rec["primary_jump_source"],
            "conflict": rec["conflict"],
        })

    tier, comparable_groups = _compute_tier_and_groups(facts)
    video_anatomy = _build_video_anatomy(chapters, skips, transcript, video=video)

    ledger: dict[str, Any] = {
        "schema_version": 2,
        "ledger_version": "2.1",
        "tier": tier,
        "admissible_count": len(facts),
        "comparable_groups": comparable_groups,
        "facts": facts,
        "rejected_facts": rejected_facts,
        "video_anatomy": video_anatomy,
    }

    if out_path is not None:
        atomic_write_json(Path(out_path), ledger)

    return ledger


def build_ledger_from_session(session_dir: Path | str) -> dict[str, Any]:
    """Load `session.json` from `session_dir`, build LedgerV2 deterministically, and write `ledger.json` atomically."""
    sdir = Path(session_dir)
    session_path = sdir / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"session.json not found in {sdir}")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    privacy = session.get("privacy_policy") or {}
    asr_primary = bool(privacy.get("asr_primary_on_conflict", True))

    return build_ledger(
        shots=session.get("shots") or [],
        transcript=session.get("transcript") or [],
        chapters=session.get("chapters") or [],
        skips=session.get("skips") or [],
        region_map=session.get("region_map"),
        out_path=sdir / "ledger.json",
        video=session.get("video"),
        asr_primary_on_conflict=asr_primary,
    )
