from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
import textwrap
import urllib.parse
from pathlib import Path

import cairosvg
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

CJK_FONT_CANDIDATES = [
    Path("/root/.local/share/fonts/NotoSansCJKsc-Regular.otf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in CJK_FONT_CANDIDATES:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _flatten_to_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


_SUB_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUP_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _normalize_svg_subscripts(svg_bytes: bytes) -> bytes:
    """Replace Unicode subscript/superscript digits (missing in Noto Sans CJK SC) with SVG <tspan>."""
    try:
        s = svg_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return svg_bytes
    if not any(ch in s for ch in "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹"):
        return svg_bytes
    import re
    s = re.sub(
        r"([₀₁₂₃₄₅₆₇₈₉]+)([^<]?)",
        lambda m: f'<tspan font-size="0.68em" dy="0.22em">{m.group(1).translate(_SUB_DIGITS)}</tspan>'
        + (f'<tspan dy="-0.22em">{m.group(2)}</tspan>' if m.group(2) else ""),
        s,
    )
    s = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)([^<]?)",
        lambda m: f'<tspan font-size="0.68em" dy="-0.32em">{m.group(1).translate(_SUP_DIGITS)}</tspan>'
        + (f'<tspan dy="0.32em">{m.group(2)}</tspan>' if m.group(2) else ""),
        s,
    )
    return s.encode("utf-8")


def rasterize_svg_bytes(svg_bytes: bytes, scale: float = 2.0) -> bytes:
    svg_bytes = _normalize_svg_subscripts(svg_bytes)
    png_bytes = cairosvg.svg2png(bytestring=svg_bytes, scale=scale)
    img = Image.open(io.BytesIO(png_bytes))
    img = _flatten_to_white(img)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def prepare_wechat_image(
    source: Path | bytes,
    filename_hint: str = "image.png",
    max_bytes: int = 920_000,
    max_width: int = 1400,
) -> tuple[bytes, str]:
    """Convert any local image (PNG/JPG/WEBP/SVG/GIF) to WeChat-compatible PNG/JPG under 1MB."""
    if isinstance(source, Path):
        raw = source.read_bytes()
        ext = source.suffix.lower()
        stem = source.stem
    else:
        raw = source
        ext = Path(filename_hint).suffix.lower() or ".png"
        stem = Path(filename_hint).stem or "image"

    if ext == ".svg":
        raw = rasterize_svg_bytes(raw, scale=2.0)
        ext = ".png"

    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)
    img = _flatten_to_white(img)

    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)

    # Try PNG first (crisper for charts/diagrams/formulas)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    if len(data) <= max_bytes:
        return data, f"{stem}.png"

    # Fallback to high-quality JPEG, stepping down quality/width if needed
    for quality in (92, 85, 78, 70):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data, f"{stem}.jpg"

    # Last resort: shrink width
    cur = img
    while len(data) > max_bytes and cur.width > 480:
        cur = cur.resize((int(cur.width * 0.8), max(1, int(cur.height * 0.8))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        cur.save(buf, format="JPEG", quality=75, optimize=True)
        data = buf.getvalue()
    return data, f"{stem}.jpg"


def render_latex_to_png(tex: str, display: bool, cache_dir: Path) -> bytes:
    """Render a LaTeX formula to crisp 2x retina PNG bytes (Zhihu MathJax SVG primary, CodeCogs fallback)."""
    math_cache = cache_dir / "math"
    math_cache.mkdir(parents=True, exist_ok=True)
    cleaned = tex.strip()
    ver = "v3" if any(ord(c) > 127 for c in cleaned) else "v2"
    key = hashlib.sha256(f"{ver}:{'D' if display else 'I'}:{cleaned}".encode("utf-8")).hexdigest()
    cache_path = math_cache / f"{key}.png"
    if cache_path.exists():
        return cache_path.read_bytes()

    raw_png: bytes | None = None
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

    # Primary: Zhihu MathJax SVG endpoint (fast & reliable in China, full MathJax support)
    try:
        zhihu_tex = f"\\displaystyle {cleaned}" if display else cleaned
        zhihu_url = f"https://www.zhihu.com/equation?tex={urllib.parse.quote(zhihu_tex, safe='')}"
        resp = requests.get(zhihu_url, headers=headers, timeout=(5, 10))
        resp.raise_for_status()
        if b"<svg" in resp.content[:512]:
            scale = 2.6 if display else 2.0
            svg_bytes = resp.content
            if b"<text" in svg_bytes:
                svg_str = svg_bytes.decode("utf-8", errors="ignore")
                svg_str = re.sub(
                    r"<text([^>]*)>",
                    lambda m: '<text' + re.sub(r'\sfont-family="[^"]*"', '', m.group(1)) + ' font-family="Noto Sans CJK SC">',
                    svg_str,
                )
                svg_bytes = svg_str.encode("utf-8")
            raw_png = rasterize_svg_bytes(svg_bytes, scale=scale)
    except Exception:
        raw_png = None

    # Fallback: CodeCogs PNG
    if raw_png is None:
        dpi = 220 if display else 155
        prefix = f"\\dpi{{{dpi}}}\\bg{{white}}"
        query_tex = f"{prefix}\\displaystyle {cleaned}" if display else f"{prefix}{cleaned}"
        url = f"https://latex.codecogs.com/png.image?{urllib.parse.quote(query_tex, safe='')}"
        resp = requests.get(url, headers=headers, timeout=(6, 12))
        resp.raise_for_status()
        raw_png = resp.content

    img = Image.open(io.BytesIO(raw_png))
    img = _flatten_to_white(img)
    pad_x = 14 if display else 4
    pad_y = 10 if display else 3
    canvas = Image.new("RGB", (img.width + pad_x * 2, img.height + pad_y * 2), (255, 255, 255))
    canvas.paste(img, (pad_x, pad_y))
    out = io.BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    png_bytes = out.getvalue()
    cache_path.write_bytes(png_bytes)
    return png_bytes


def render_mermaid_to_png(code: str, cache_dir: Path) -> bytes:
    """Render a Mermaid diagram to PNG bytes via mermaid.ink with local disk cache."""
    mermaid_cache = cache_dir / "mermaid"
    mermaid_cache.mkdir(parents=True, exist_ok=True)
    cleaned = code.strip()
    key = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    cache_path = mermaid_cache / f"{key}.png"
    if cache_path.exists():
        return cache_path.read_bytes()

    state = json.dumps({"code": cleaned, "mermaid": {"theme": "default"}}, ensure_ascii=False)
    b64 = base64.urlsafe_b64encode(state.encode("utf-8")).decode("ascii")
    url = f"https://mermaid.ink/img/{b64}?type=png&bgColor=FFFFFF"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    png_bytes, _ = prepare_wechat_image(resp.content, filename_hint=f"mermaid-{key[:8]}.png")
    cache_path.write_bytes(png_bytes)
    return png_bytes


def _wrap_cjk_title(title: str, max_units: float = 16.5, max_lines: int = 3) -> list[str]:
    """Wrap mixed CJK/ASCII title cleanly, preferring breaks at Chinese punctuation."""
    s = title.strip()
    # First split on natural major dividers (？ ： ｜) if it gives clean 2-3 lines
    parts = [p.strip() for p in re.split(r"(?<=[？?：:｜|])", s) if p.strip()]
    if 1 < len(parts) <= max_lines and all(
        sum(1.0 if ord(c) > 127 else 0.56 for c in p) <= max_units + 1.5 for p in parts
    ):
        return parts

    lines: list[str] = []
    cur = ""
    units = 0.0
    for ch in s:
        w = 1.0 if ord(ch) > 127 else 0.56
        if units + w > max_units and cur:
            lines.append(cur.strip())
            cur = ch
            units = w
        else:
            cur += ch
            units += w
    if cur.strip():
        lines.append(cur.strip())
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:-1] + "…"
    return lines


_EDITORIAL_PALETTES = [
    # (accent, glow1, glow2, geo_stroke, pill_bg, pill_fg)
    ("#2B4C7E", "#D6E6F7", "#F2E6D8", "#93B4D4", "#EAE6DE", "#3E4C5E"),  # Mineral Blue & Warm Sand
    ("#2F5D50", "#D7EBE3", "#F1E8DA", "#8FBBA9", "#E9E7E0", "#395149"),  # Sage & Ivory
    ("#433878", "#E2DFF5", "#F3E5DA", "#A8A0D4", "#ECE9E2", "#474263"),  # Muted Indigo & Parchment
    ("#7C4D3B", "#F3E1D4", "#DCE7F0", "#C99F8D", "#EFEAE2", "#5C473E"),  # Terracotta & Mist
]


def _render_editorial_cover_svg(
    title: str,
    account_name: str,
    subtitle: str = "",
    tags: list[str] | None = None,
) -> bytes:
    """Render a minimalist Nature/Notion-style warm-paper editorial cover (900x383) via SVG -> PNG."""
    idx = int(hashlib.md5(title.encode("utf-8")).hexdigest()[:8], 16) % len(_EDITORIAL_PALETTES)
    accent, glow1, glow2, geo_stroke, pill_bg, pill_fg = _EDITORIAL_PALETTES[idx]

    safe_title = title.strip()
    lines = _wrap_cjk_title(safe_title, max_units=16.5, max_lines=3)
    font_size = 38 if len(lines) <= 2 else 33
    line_step = 54 if len(lines) <= 2 else 46
    start_y = 166 if len(lines) <= 2 else 148

    title_svg_parts = []
    for i, line in enumerate(lines):
        y = start_y + i * line_step
        title_svg_parts.append(
            f'<text x="72" y="{y}" font-family="Noto Sans CJK SC, sans-serif" '
            f'font-size="{font_size}" font-weight="700" fill="#182230">{html.escape(line)}</text>'
        )
    title_svg = "\n  ".join(title_svg_parts)

    # Bottom tags (max 3 clean pills)
    pills_svg_parts = []
    clean_tags = [t.translate(_SUB_DIGITS).translate(_SUP_DIGITS).strip() for t in (tags or []) if t.strip()][:3]
    px = 72
    py = 318
    for tg in clean_tags:
        vis_w = sum(13.5 if ord(c) > 127 else 8.2 for c in tg)
        pw = int(vis_w + 26)
        if px + pw > 580:
            break
        pills_svg_parts.append(
            f'<rect x="{px}" y="{py - 21}" width="{pw}" height="30" rx="15" fill="{pill_bg}" />'
            f'<text x="{px + pw / 2:.1f}" y="{py - 1}" text-anchor="middle" '
            f'font-family="Noto Sans CJK SC, sans-serif" font-size="14" fill="{pill_fg}">{html.escape(tg)}</text>'
        )
        px += pw + 10
    pills_svg = "\n  ".join(pills_svg_parts)

    brand = html.escape((account_name or "Yukki的具身手记").strip())

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="383" viewBox="0 0 900 383">
  <defs>
    <linearGradient id="paperBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FCFBF8"/>
      <stop offset="55%" stop-color="#F7F4EE"/>
      <stop offset="100%" stop-color="#F2EEE6"/>
    </linearGradient>
    <radialGradient id="softGlow1" cx="82%" cy="22%" r="48%">
      <stop offset="0%" stop-color="{glow1}" stop-opacity="0.92"/>
      <stop offset="65%" stop-color="{glow1}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{glow1}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="softGlow2" cx="68%" cy="88%" r="42%">
      <stop offset="0%" stop-color="{glow2}" stop-opacity="0.85"/>
      <stop offset="70%" stop-color="{glow2}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{glow2}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{accent}" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="{geo_stroke}" stop-opacity="0.35"/>
    </linearGradient>
  </defs>

  <!-- Warm paper base + soft ambient gradients -->
  <rect width="900" height="383" fill="url(#paperBg)"/>
  <rect width="900" height="383" fill="url(#softGlow1)"/>
  <rect width="900" height="383" fill="url(#softGlow2)"/>

  <!-- Subtle minimalist editorial border frame -->
  <rect x="20" y="20" width="860" height="343" rx="14" fill="none" stroke="#E5E0D5" stroke-width="1"/>

  <!-- Right-side restrained geometric motif (orbits, nodes, architectural lines) -->
  <g opacity="0.72">
    <circle cx="765" cy="186" r="142" fill="none" stroke="{geo_stroke}" stroke-width="1.2" opacity="0.55"/>
    <circle cx="765" cy="186" r="96" fill="none" stroke="{geo_stroke}" stroke-width="1" stroke-dasharray="5 6" opacity="0.7"/>
    <circle cx="765" cy="186" r="46" fill="{glow1}" opacity="0.55"/>
    <circle cx="765" cy="186" r="46" fill="none" stroke="{accent}" stroke-width="1.2" opacity="0.4"/>
    <line x1="600" y1="308" x2="852" y2="74" stroke="{geo_stroke}" stroke-width="1" opacity="0.45"/>
    <circle cx="765" cy="186" r="5" fill="{accent}" opacity="0.85"/>
    <circle cx="670" cy="186" r="4" fill="{accent}" opacity="0.55"/>
    <circle cx="833" cy="118" r="4.5" fill="#FFFFFF" stroke="{accent}" stroke-width="1.6"/>
    <circle cx="716" cy="270" r="3.5" fill="{accent}" opacity="0.45"/>
  </g>

  <!-- Top brand eyebrow -->
  <rect x="72" y="64" width="28" height="3" rx="1.5" fill="url(#accentGrad)"/>
  <text x="110" y="71" font-family="Noto Sans CJK SC, sans-serif" font-size="16" font-weight="500" fill="{accent}" letter-spacing="1.5">{brand}</text>

  <!-- Main article title -->
  {title_svg}

  <!-- Subtle bottom tag pills -->
  {pills_svg}
</svg>"""
    return rasterize_svg_bytes(svg.encode("utf-8"), scale=2.0)


def build_cover_image(
    source_path: Path | None,
    title: str,
    account_name: str,
    subtitle: str = "",
    tags: list[str] | None = None,
    prefer_card: bool = False,
) -> tuple[bytes, str]:
    """Create a 900x383 (2.35:1) cover image for WeChat Draft Box."""
    target_w, target_h = 900, 383

    use_source = False
    img: Image.Image | None = None
    if source_path and source_path.exists() and not prefer_card:
        raw = source_path.read_bytes()
        if source_path.suffix.lower() == ".svg":
            raw = rasterize_svg_bytes(raw, scale=2.0)
        cand = Image.open(io.BytesIO(raw))
        cand = ImageOps.exif_transpose(cand)
        cand = _flatten_to_white(cand)
        src_ratio = cand.width / float(cand.height)
        # Only use article image as cover if it's explicitly named cover.* or wide landscape (>= 1.25)
        if source_path.stem.lower() == "cover" or src_ratio >= 1.25:
            img = cand
            use_source = True

    if use_source and img is not None:
        src_ratio = img.width / float(img.height)
        if 1.6 <= src_ratio <= 3.0:
            fitted = ImageOps.fit(img, (target_w, target_h), method=Image.Resampling.LANCZOS)
        else:
            canvas = Image.new("RGB", (target_w, target_h), (248, 250, 252))
            pad = 24
            contained = ImageOps.contain(
                img, (target_w - pad * 2, target_h - pad * 2), method=Image.Resampling.LANCZOS
            )
            x = (target_w - contained.width) // 2
            y = (target_h - contained.height) // 2
            canvas.paste(contained, (x, y))
            fitted = canvas
    else:
        png_bytes = _render_editorial_cover_svg(
            title=title,
            account_name=account_name,
            subtitle=subtitle,
            tags=tags,
        )
        fitted = Image.open(io.BytesIO(png_bytes)).resize((target_w, target_h), Image.Resampling.LANCZOS)

    out = io.BytesIO()
    fitted.save(out, format="JPEG", quality=93, optimize=True)
    return out.getvalue(), "cover.jpg"
