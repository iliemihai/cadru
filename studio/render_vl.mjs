// Vega-Lite 6.5 -> Vega 6.4 -> standalone SVG + scenegraph JSON with Font Truth + SVG Mark Tagging.
// Usage: node studio/render_vl.mjs <spec.vl.json> <out.svg> <out.scene.json>
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { registerFont, createCanvas } from "canvas";
import * as vl from "vega-lite";
import * as vega from "vega";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FONTS_DIR = path.resolve(__dirname, "..", "fonts");
const MANIFEST_PATH = path.join(FONTS_DIR, "manifest.json");

// 1. Register ALL static OFL TTFs from fonts/manifest.json BEFORE vega.parse (fixes -22% mono width drift!)
function registerManifestFonts() {
  const registered = new Set();
  if (fs.existsSync(MANIFEST_PATH)) {
    try {
      const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
      for (const entry of manifest.entries || []) {
        const absPath = path.resolve(FONTS_DIR, entry.file || "");
        if (!fs.existsSync(absPath)) continue;
        const key = `${absPath}|${entry.family}|${entry.weight}|${entry.style}`;
        if (registered.has(key)) continue;
        registered.add(key);
        try {
          registerFont(absPath, {
            family: String(entry.family),
            weight: String(entry.weight ?? 400),
            style: String(entry.style || "normal"),
          });
        } catch {
          // Ignore duplicate or unsupported platform registration gracefully
        }
      }
    } catch {
      // Fall back below if manifest cannot be parsed
    }
  }
  // Legacy fallback registrations for pre-v2 specs if TTFs still reside on disk
  const legacy = [
    ["Switzer", "Switzer-Regular.ttf", "400", "normal"],
    ["Switzer", "Switzer-Medium.ttf", "600", "normal"],
    ["Noto Serif", "NotoSerif-Regular.ttf", "400", "normal"],
    ["Noto Serif", "NotoSerif-SemiBold.ttf", "600", "normal"],
    ["Noto Serif", "NotoSerif-Bold.ttf", "700", "normal"],
    ["Noto Serif", "NotoSerif-Italic.ttf", "400", "italic"],
    ["Geist Mono", "GeistMono-Regular.ttf", "400", "normal"],
  ];
  for (const [family, fname, weight, style] of legacy) {
    const absPath = path.resolve(FONTS_DIR, fname);
    if (!fs.existsSync(absPath)) continue;
    const key = `${absPath}|${family}|${weight}|${style}`;
    if (registered.has(key)) continue;
    registered.add(key);
    try {
      registerFont(absPath, { family, weight, style });
    } catch {
      // Ignore
    }
  }
}

registerManifestFonts();

// Optional direct text-measurement mode for 4-engine font width parity checks
if (process.argv[2] === "--measure") {
  const payload = JSON.parse(process.argv[3] || "{}");
  const queries = Array.isArray(payload) ? payload : [payload];
  const ctx = createCanvas(800, 120).getContext("2d");
  const out = queries.map((q) => {
    const family = q.family || "Inter";
    const size = Number(q.size || 16);
    const weight = String(q.weight || 400);
    const style = String(q.style || "normal");
    ctx.font = `${style} ${weight} ${size}px "${family}", "STIX Two Math", "Noto Sans Symbols 2", "Noto Music"`;
    const m = ctx.measureText(String(q.text || ""));
    return { text: q.text, family, size, weight, style, width: m.width };
  });
  console.log(JSON.stringify(out));
  process.exit(0);
}

const [specPath, svgPath, scenePath] = process.argv.slice(2);
if (!specPath || !svgPath || !scenePath) {
  console.error("Usage: node render_vl.mjs <spec.vl.json> <out.svg> <out.scene.json>");
  process.exit(2);
}

function escapeXmlAttr(val) {
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function extractMarkMetadataGroups(root) {
  const groups = [];
  const interactiveTypes = new Set(["rect", "symbol", "arc", "rule", "line", "area"]);

  function walk(node) {
    if (!node || typeof node !== "object") return;
    if (node.role === "mark" && interactiveTypes.has(node.marktype)) {
      const items = Array.isArray(node.items) ? node.items : [];
      const meta = items.map((it) => {
        const d = it && typeof it.datum === "object" && it.datum ? it.datum : {};
        const factId = d._fact_id ?? d.fact_id ?? null;
        const rawT = d._t_s ?? d.t_s ?? null;
        const tS = rawT !== null && rawT !== undefined && rawT !== "" && Number.isFinite(Number(rawT))
          ? Number(rawT)
          : null;
        return { factId: factId ? String(factId) : null, tS };
      });
      if (meta.some((m) => m.factId !== null || m.tS !== null)) {
        groups.push({
          marktype: node.marktype,
          name: node.name || "",
          items: meta,
        });
      }
      return;
    }
    if (Array.isArray(node.items)) {
      for (const child of node.items) walk(child);
    }
  }

  walk(root);
  return groups;
}

function tagSvgMarks(svg, root) {
  const groups = extractMarkMetadataGroups(root);
  if (!groups.length) return svg;

  // Match each <g class="mark-<type> role-mark ...">...</g> in document order
  let groupCursor = 0;
  return svg.replace(
    /<g\b([^>]*\bclass="mark-([a-z]+)\s+role-mark([^"]*)"[^>]*)>([\s\S]*?)<\/g>/g,
    (full, openAttrs, marktype, restClass, inner) => {
      // Find next matching metadata group at or after cursor
      let matchIdx = -1;
      const clsName = restClass.trim().split(/\s+/)[0] || "";
      for (let i = groupCursor; i < groups.length; i++) {
        const g = groups[i];
        if (g.marktype === marktype && (!g.name || !clsName || g.name === clsName)) {
          matchIdx = i;
          break;
        }
      }
      if (matchIdx === -1) return full;
      const group = groups[matchIdx];
      groupCursor = matchIdx + 1;

      let itemIdx = 0;
      const taggedInner = inner.replace(
        /<(path|rect|circle|polygon|line)\b([^>]*?)(\/?)>/g,
        (elFull, tag, attrs, selfClose) => {
          const info = group.items[itemIdx] || (group.items.length === 1 ? group.items[0] : null);
          itemIdx += 1;
          if (!info || (info.factId === null && info.tS === null)) return elFull;
          let extra = "";
          if (info.factId !== null && !/\bdata-fact-id=/.test(attrs)) {
            extra += ` data-fact-id="${escapeXmlAttr(info.factId)}"`;
          }
          if (info.tS !== null && !/\bdata-t=/.test(attrs)) {
            const tStr = Number.isInteger(info.tS) ? String(info.tS) : info.tS.toFixed(1);
            extra += ` data-t="${escapeXmlAttr(tStr)}"`;
          }
          return `<${tag}${attrs}${extra}${selfClose}>`;
        }
      );
      return `<g${openAttrs}>${taggedInner}</g>`;
    }
  );
}

const spec = JSON.parse(fs.readFileSync(specPath, "utf8"));
const compiled = vl.compile(spec);
const runtime = vega.parse(compiled.spec);
const view = new vega.View(runtime, { renderer: "none" });
let svg = "";
let origin = [0, 0];
let scenegraph = null;
try {
  await view.runAsync();
  svg = await view.toSVG();
  svg = tagSvgMarks(svg, view.scenegraph().root);
  fs.writeFileSync(svgPath, svg, "utf8");

  // Extract actual root <g ... transform="translate(ox,oy)"> placed inside the SVG (includes padding + axis offset)
  const rootTranslate = svg.match(
    /<svg[^>]*>(?:\s*<rect[^>]*(?:\/>|><\/rect>))?\s*<g[^>]*\btransform="translate\(([+\-\d.eE]+)[,\s]+([+\-\d.eE]+)\)"/
  );
  origin = rootTranslate ? [Number(rootTranslate[1]), Number(rootTranslate[2])] : view.origin();
  scenegraph = JSON.parse(vega.sceneToJSON(view.scenegraph().root));
} finally {
  try {
    view.finalize();
  } catch {
    // Ignore cleanup errors
  }
}

const svgOpenTag = (svg.match(/<svg[^>]*>/) || [""])[0];
const wMatch = svgOpenTag.match(/\bwidth="([\d.]+)"/);
const hMatch = svgOpenTag.match(/\bheight="([\d.]+)"/);
const vbMatch = svgOpenTag.match(/\bviewBox="[+\-\d.eE]+[\s,]+[+\-\d.eE]+[\s,]+([\d.eE+]+)[\s,]+([\d.eE+]+)"/);

const width = wMatch ? Number(wMatch[1]) : (vbMatch ? Number(vbMatch[1]) : Number(spec.width || 800));
const height = hMatch ? Number(hMatch[1]) : (vbMatch ? Number(vbMatch[2]) : Number(spec.height || 400));

fs.writeFileSync(
  scenePath,
  JSON.stringify({
    width,
    height,
    origin,
    scenegraph,
    versions: {
      "vega-lite": vl.version,
      vega: vega.version,
    },
  }),
  "utf8"
);
console.log(`vega-lite ${vl.version} / vega ${vega.version} (${width}x${height})`);
