from __future__ import annotations

import base64
import hashlib
import io
import json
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
    key = hashlib.sha256(f"v2:{'D' if display else 'I'}:{cleaned}".encode("utf-8")).hexdigest()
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
            raw_png = rasterize_svg_bytes(resp.content, scale=scale)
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


def _wrap_cjk_title(title: str, max_units: float = 17.5, max_lines: int = 3) -> list[str]:
    """Wrap mixed CJK/ASCII title cleanly by visual character width."""
    lines: list[str] = []
    cur = ""
    units = 0.0
    for ch in title.strip():
        w = 1.0 if ord(ch) > 127 else 0.56
        if units + w > max_units and cur:
            lines.append(cur.strip())
            cur = ch
            units = w
            if len(lines) >= max_lines - 1:
                # Let last line collect remainder up to limit
                pass
        else:
            cur += ch
            units += w
    if cur.strip():
        lines.append(cur.strip())
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:-1] + "…"
    return lines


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
        # Only use article image as cover if it's reasonably landscape (>= 1.25) or explicitly named cover.*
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
        # Minimalist deep-slate scholarly cover card (works great in both 2.35:1 and 1:1 crops)
        fitted = Image.new("RGB", (target_w, target_h), (15, 23, 42))
        draw = ImageDraw.Draw(fitted)

        # Subtle architectural grid lines
        for gx in range(0, target_w, 45):
            draw.line([(gx, 0), (gx, target_h)], fill=(23, 35, 60), width=1)
        for gy in range(0, target_h, 45):
            draw.line([(0, gy), (target_w, gy)], fill=(23, 35, 60), width=1)

        # Top accent bar & left vertical indicator
        draw.rectangle([0, 0, target_w, 6], fill=(56, 189, 248))
        draw.rectangle([62, 62, 68, 320], fill=(56, 189, 248))

        brand_font = _load_font(22)
        title_font = _load_font(38)
        sub_font = _load_font(19)

        # Brand header
        draw.text((92, 62), account_name or "Yukki的具身手记", fill=(125, 211, 252), font=brand_font)

        # Cleanly wrapped title (normalize Unicode subscript digits for Noto Sans CJK SC)
        safe_title = title.translate(_SUB_DIGITS).translate(_SUP_DIGITS)
        wrapped_lines = _wrap_cjk_title(safe_title, max_units=17.5, max_lines=3)
        y = 114
        for wl in wrapped_lines:
            draw.text((92, y), wl, fill=(248, 250, 252), font=title_font)
            y += 54

        # Bottom tags or subtitle
        footer_text = ""
        if tags:
            footer_text = "  ·  ".join(t.translate(_SUB_DIGITS) for t in tags[:4])
        elif subtitle:
            footer_text = textwrap.shorten(subtitle.translate(_SUB_DIGITS).strip(), width=38, placeholder="…")
        if footer_text:
            draw.text((92, 294), footer_text, fill=(148, 163, 184), font=sub_font)

    out = io.BytesIO()
    fitted.save(out, format="JPEG", quality=92, optimize=True)
    return out.getvalue(), "cover.jpg"
