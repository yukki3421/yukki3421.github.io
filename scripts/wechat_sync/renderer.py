from __future__ import annotations

import base64
import html
import io
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml
from bs4 import BeautifulSoup, NavigableString, Tag
from markdown_it import MarkdownIt
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name

from media_utils import (
    prepare_wechat_image,
    render_latex_to_png,
    render_mermaid_to_png,
)

ImageUploader = Callable[[bytes, str], str]

# Color palette: scholarly deep-navy & ink
ACCENT = "#1e3a5f"
ACCENT_SOFT = "#3b6ea5"
TEXT_MAIN = "#22272e"
TEXT_MUTED = "#6b7280"
BG_SOFT = "#f8fafc"
BORDER_COLOR = "#e2e8f0"

# Greek & symbol map for clean native HTML inline math
LATEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "ell": "ℓ", "infty": "∞", "partial": "∂", "nabla": "∇",
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
    "approx": "≈", "sim": "∼", "equiv": "≡", "propto": "∝",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒", "leftrightarrow": "↔",
    "forall": "∀", "exists": "∃", "mid": "|", "top": "⊤", "perp": "⊥",
    "ldots": "…", "cdots": "⋯", "dots": "…",
}

BLACKBOARD_MAP = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "E": "𝔼", "P": "ℙ", "Q": "ℚ", "C": "ℂ"}

COMPLEX_LATEX_RE = re.compile(
    r"\\(?:frac|dfrac|tfrac|sum|prod|int|lim|begin|end|matrix|bmatrix|pmatrix|cases|"
    r"hat|bar|tilde|vec|dot|ddot|overline|underline|widehat|widetilde|underbrace|overbrace|"
    r"left|right|big|Big|bigg|Bigg|stackrel|overset|underset|binom|choose)\b"
)


def try_inline_math_to_html(tex: str) -> str | None:
    """Convert simple inline LaTeX (variables, sub/superscripts, Greek, simple ops) to crisp native HTML.
    Returns None if the expression needs image rendering (fractions, sums, hats, etc.)."""
    s = tex.strip()
    if not s or COMPLEX_LATEX_RE.search(s):
        return None
    # Bail out on nested braces inside scripts or complex sqrt with nested braces
    if r"\sqrt" in s:
        # Only allow simple \sqrt{X} without nested braces
        if not re.fullmatch(r"(?:[^\\]|\\(?:alpha|beta|gamma|delta|epsilon|theta|lambda|mu|pi|sigma|tau|omega|Delta|Sigma|sqrt\{[^{}]+\}|mathrm\{[^{}]+\}|text\{[^{}]+\}|operatorname\{[^{}]+\}|mathbf\{[^{}]+\}|mathbb\{[A-Z]\}|[a-zA-Z]+))*", s):
            return None

    # Handle \sqrt{...} -> √(...) or √X
    def _rep_sqrt(m: re.Match) -> str:
        inner = m.group(1).strip()
        if len(inner) == 1 or re.fullmatch(r"[A-Za-z0-9]+", inner):
            return f"√{inner}"
        return f"√({inner})"

    s = re.sub(r"\\sqrt\{([^{}]+)\}", _rep_sqrt, s)

    # Handle \mathbb{R} -> ℝ
    def _rep_bb(m: re.Match) -> str:
        ch = m.group(1).strip()
        return BLACKBOARD_MAP.get(ch, ch)

    s = re.sub(r"\\mathbb\{([A-Z])\}", _rep_bb, s)

    # Handle \mathrm{...}, \text{...}, \operatorname{...}, \mathbf{...}
    upright_tokens: list[tuple[str, str]] = []

    def _stash_upright(m: re.Match) -> str:
        cmd, inner = m.group(1), m.group(2)
        tok = f"@@UP{len(upright_tokens)}@@"
        if cmd == "mathbf":
            style = "font-style:normal; font-weight:700;"
        elif cmd == "texttt":
            style = "font-family:Menlo,Monaco,Consolas,monospace; font-size:13.5px; font-style:normal; background:#f1f5f9; padding:1px 4px; border-radius:3px;"
        else:
            style = "font-style:normal;"
        upright_tokens.append((tok, f'<span style="{style}">{html.escape(inner)}</span>'))
        return tok

    s = re.sub(r"\\(mathrm|text|operatorname|mathbf|texttt)\{([^{}]+)\}", _stash_upright, s)

    # Replace known LaTeX spacing commands
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\:", " ").replace(r"\!", "")
    s = re.sub(r"\\q?quad\b", "  ", s)
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\%", "%").replace(r"\_", "_")

    # Replace known Greek/operator commands
    def _rep_sym(m: re.Match) -> str:
        name = m.group(1)
        if name in LATEX_SYMBOLS:
            return LATEX_SYMBOLS[name]
        # Unknown command -> bail out to PNG renderer
        raise ValueError(f"unsupported command: \\{name}")

    try:
        s = re.sub(r"\\([a-zA-Z]+)", _rep_sym, s)
    except ValueError:
        return None

    # If any stray backslash remains, bail out
    if "\\" in s:
        return None

    # Escape HTML special chars before adding <sub>/<sup>
    s = html.escape(s)

    # Subscripts and superscripts: _{...}, ^{...}, _x, ^x
    sub_style = "font-size:0.74em; line-height:0; vertical-align:-0.22em;"
    sup_style = "font-size:0.74em; line-height:0; vertical-align:0.35em;"

    s = re.sub(r"_\{([^{}]+)\}", rf'<sub style="{sub_style}">\1</sub>', s)
    s = re.sub(r"\^\{([^{}]+)\}", rf'<sup style="{sup_style}">\1</sup>', s)
    s = re.sub(r"_([A-Za-z0-9α-ωΑ-Ω])", rf'<sub style="{sub_style}">\1</sub>', s)
    s = re.sub(r"\^([A-Za-z0-9α-ωΑ-Ω⊤*+-])", rf'<sup style="{sup_style}">\1</sup>', s)

    # If unparsed braces remain, bail out
    if "{" in s or "}" in s:
        return None

    # Style single Latin letters italic while keeping digits/operators upright cleanly
    # Restore upright tokens
    for tok, rep in upright_tokens:
        s = s.replace(html.escape(tok), rep)

    # Make operators nicely spaced when tight
    s = re.sub(r"\s*=\s*", " = ", s)
    s = re.sub(r"\s*([≤≥≠≈→⇒∈×·])\s*", r" \1 ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()

    return (
        f'<span style="font-family:Georgia,\'Times New Roman\',serif; font-size:15.5px; '
        f'color:#111827; padding:0 1px;">{s}</span>'
    )


@dataclass
class RenderedPost:
    source_path: Path
    title: str
    date: str
    digest: str
    tags: list[str]
    draft: bool
    blog_url: str
    wechat_html: str
    cover_candidate: Path | None
    stats: dict[str, int] = field(default_factory=dict)


def read_markdown_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_frontmatter(raw_text: str) -> tuple[dict, str]:
    if raw_text.startswith("---"):
        m = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", raw_text, re.DOTALL)
        if m:
            meta = yaml.safe_load(m.group(1)) or {}
            return meta, m.group(2)
    return {}, raw_text


def post_path_to_blog_url(post_path: Path, repo_root: Path, base_url: str) -> str:
    rel = post_path.relative_to(repo_root / "content").as_posix()
    if rel.endswith("/index.md"):
        slug = rel[: -len("/index.md")]
    elif rel.endswith("/_index.md"):
        slug = rel[: -len("/_index.md")]
    elif rel.endswith(".md"):
        slug = rel[: -len(".md")]
    else:
        slug = rel
    encoded_parts = [urllib.parse.quote(part, safe="-._~") for part in slug.split("/") if part]
    return base_url.rstrip("/") + "/" + "/".join(encoded_parts) + "/"


def _parse_shortcode_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in re.finditer(r'(\w+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s]+))', attr_str):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4))
        attrs[key] = val
    return attrs


def _resolve_relref(target: str, base_url: str) -> str:
    cleaned = target.strip().strip('"').strip("'").lstrip("/")
    if cleaned.endswith("/index.md"):
        cleaned = cleaned[: -len("/index.md")]
    elif cleaned.endswith("/_index.md"):
        cleaned = cleaned[: -len("/_index.md")]
    elif cleaned.endswith(".md"):
        cleaned = cleaned[: -len(".md")]
    encoded_parts = [urllib.parse.quote(p, safe="-._~") for p in cleaned.split("/") if p]
    return base_url.rstrip("/") + "/" + "/".join(encoded_parts) + "/"


def _resolve_local_image(src: str, post_dir: Path, repo_root: Path) -> Path | None:
    src = src.strip()
    if src.startswith(("http://", "https://", "data:")):
        return None
    if src.startswith("/"):
        candidate = repo_root / "static" / src.lstrip("/")
        if candidate.exists():
            return candidate
        candidate2 = repo_root / "assets" / src.lstrip("/")
        if candidate2.exists():
            return candidate2
        return None
    candidate = (post_dir / src).resolve()
    if candidate.exists():
        return candidate
    return None


def _highlight_code(code: str, lang: str) -> str:
    lang_clean = (lang or "").strip().lower()
    try:
        lexer = get_lexer_by_name(lang_clean) if lang_clean else TextLexer()
    except Exception:
        lexer = TextLexer()

    formatter = HtmlFormatter(noclasses=True, style="friendly", nowrap=True)
    highlighted = highlight(code.rstrip("\n"), lexer, formatter)
    highlighted = highlighted.replace("\t", "    ")
    label = (
        f'<div style="font-size:11px; color:#64748b; padding:6px 12px 4px; '
        f'border-bottom:1px solid #e2e8f0; font-family:Menlo,Consolas,monospace; '
        f'text-transform:uppercase; letter-spacing:0.6px;">{html.escape(lang_clean)}</div>'
        if lang_clean
        else ""
    )
    return (
        f'<section style="margin:16px 0; border-radius:6px; background:{BG_SOFT}; border:1px solid {BORDER_COLOR}; overflow:hidden;">'
        f"{label}"
        f'<pre style="margin:0; padding:12px 14px; overflow-x:auto; font-size:13px; line-height:1.6; '
        f'font-family:Menlo,Monaco,Consolas,monospace; color:#1e293b; white-space:pre;">'
        f"<code>{highlighted}</code></pre></section>"
    )


def _image_dimensions(png_bytes: bytes) -> tuple[int, int]:
    try:
        img = Image.open(io.BytesIO(png_bytes))
        return img.width, img.height
    except Exception:
        return 120, 36


def _is_caption_paragraph(node: Tag | None) -> bool:
    """Detect if the next sibling <p> is already an italicized figure caption like '*图 1 · ...*'."""
    if not isinstance(node, Tag) or node.name != "p":
        return False
    txt = node.get_text().strip()
    if re.match(r"^(图|表|Figure|Fig\.?)\s*\d+", txt):
        return True
    # Sole <em> child starting with 图/表
    em = node.find("em")
    if em and len(txt) > 0 and em.get_text().strip().startswith(("图", "表", "Fig")):
        return True
    return False


def render_post_to_wechat(
    post_path: Path,
    repo_root: Path,
    cache_dir: Path,
    image_uploader: ImageUploader,
    account_name: str = "Yukki的具身手记",
    base_url: str = "https://yukki3421.github.io/",
) -> RenderedPost:
    raw_text = read_markdown_text(post_path)
    meta, body = parse_frontmatter(raw_text)
    post_dir = post_path.parent

    title = str(meta.get("title") or post_path.stem).strip()
    date_val = str(meta.get("date") or "").strip()
    digest = str(meta.get("description") or meta.get("summary") or "").strip()
    tags = [str(t) for t in (meta.get("tags") or [])]
    draft = bool(meta.get("draft", False))
    blog_url = post_path_to_blog_url(post_path, repo_root, base_url)

    stats = {
        "images": 0,
        "formulas_display": 0,
        "formulas_inline_html": 0,
        "formulas_inline_img": 0,
        "mermaid": 0,
        "footnotes": 0,
    }
    cover_candidate: Path | None = None

    cover_meta = meta.get("cover")
    if isinstance(cover_meta, dict) and cover_meta.get("image"):
        cover_candidate = _resolve_local_image(str(cover_meta["image"]), post_dir, repo_root)
    elif isinstance(cover_meta, str) and cover_meta:
        cover_candidate = _resolve_local_image(cover_meta, post_dir, repo_root)
    if cover_candidate is None:
        for cname in ("cover.png", "cover.jpg", "cover.jpeg", "cover.webp"):
            if (post_dir / cname).exists():
                cover_candidate = post_dir / cname
                break

    # 1. Resolve Hugo shortcodes
    body = re.sub(
        r'\{\{<\s*relref\s+"([^"]+)"\s*>\}\}',
        lambda m: _resolve_relref(m.group(1), base_url),
        body,
    )
    body = re.sub(
        r"\{\{<\s*relref\s+'([^']+)'\s*>\}\}",
        lambda m: _resolve_relref(m.group(1), base_url),
        body,
    )

    def _replace_rawhtml(m: re.Match) -> str:
        inner = m.group(1)
        inner = re.sub(r'<span\s+id="[^"]*"\s*>\s*</span>', "", inner)
        return inner

    body = re.sub(
        r"\{\{<\s*rawhtml\s*>\}\}(.*?)\{\{<\s*/rawhtml\s*>\}\}",
        _replace_rawhtml,
        body,
        flags=re.DOTALL,
    )

    figure_placeholders: dict[str, tuple[str, str]] = {}

    def _replace_figure(m: re.Match) -> str:
        attrs = _parse_shortcode_attrs(m.group(1))
        src = attrs.get("src", "")
        caption = attrs.get("caption") or ""
        token = f"WXFIGUREPLACEHOLDER{len(figure_placeholders)}END"
        figure_placeholders[token] = (src, caption)
        return f"\n\n{token}\n\n"

    body = re.sub(r"\{\{<\s*figure\s+(.*?)\s*>\}\}", _replace_figure, body, flags=re.DOTALL)

    # 2. Protect fenced code blocks & inline code before extracting math
    code_blocks: dict[str, tuple[str, str]] = {}
    inline_codes: dict[str, str] = {}

    def _protect_fence(m: re.Match) -> str:
        lang = (m.group(1) or "").strip()
        code = m.group(2)
        token = f"WXCODEBLOCKPLACEHOLDER{len(code_blocks)}END"
        code_blocks[token] = (lang, code)
        return f"\n\n{token}\n\n"

    body = re.sub(r"```([^\n`]*)\r?\n(.*?)```", _protect_fence, body, flags=re.DOTALL)

    def _protect_inline_code(m: re.Match) -> str:
        token = f"WXINLINECODEPLACEHOLDER{len(inline_codes)}END"
        inline_codes[token] = m.group(0)
        return token

    body = re.sub(r"`[^`\n]+`", _protect_inline_code, body)

    # 3. Extract LaTeX math
    math_placeholders: dict[str, tuple[str, bool]] = {}

    def _store_math(tex: str, display: bool) -> str:
        token = f"WXMATHPLACEHOLDER{len(math_placeholders)}END"
        math_placeholders[token] = (tex.strip(), display)
        if display:
            return f"\n\n{token}\n\n"
        return token

    body = re.sub(r"\$\$(.+?)\$\$", lambda m: _store_math(m.group(1), True), body, flags=re.DOTALL)
    body = re.sub(r"\\\[(.+?)\\\]", lambda m: _store_math(m.group(1), True), body, flags=re.DOTALL)
    body = re.sub(r"\\\((.+?)\\\)", lambda m: _store_math(m.group(1), False), body, flags=re.DOTALL)

    def _replace_dollar_inline(m: re.Match) -> str:
        inner = m.group(1)
        if re.fullmatch(r"[\d,]+(?:\.\d+)?", inner.strip()):
            return m.group(0)
        return _store_math(inner, False)

    body = re.sub(r"(?<!\\)\$(?!\s)([^\n$]+?)(?<!\s)\$", _replace_dollar_inline, body)

    for token, original in inline_codes.items():
        body = body.replace(token, original)

    # 4. Render Markdown to HTML
    md = MarkdownIt("commonmark", {"html": True, "breaks": False}).enable(["table", "strikethrough"])
    raw_html = md.render(body)

    # 5. Post-process HTML
    soup = BeautifulSoup(raw_html, "html.parser")

    def _upload_local_or_keep(src: str) -> str:
        nonlocal cover_candidate
        local = _resolve_local_image(src, post_dir, repo_root)
        if local is None:
            return src
        if cover_candidate is None:
            cover_candidate = local
        img_bytes, fname = prepare_wechat_image(local)
        stats["images"] += 1
        return image_uploader(img_bytes, fname)

    def _make_figure_node(img_url: str, caption: str) -> Tag:
        sec = soup.new_tag("section", style="margin:18px 0 12px; text-align:center;")
        img_tag = soup.new_tag(
            "img",
            src=img_url,
            style="max-width:100%; height:auto; display:block; margin:0 auto; border-radius:4px;",
        )
        sec.append(img_tag)
        if caption:
            cap = soup.new_tag(
                "p",
                style=f"margin:8px 0 0; font-size:13px; line-height:1.6; color:{TEXT_MUTED}; text-align:center;",
            )
            cap.string = caption
            sec.append(cap)
        return sec

    # 5a. Replace figure placeholders
    for p in list(soup.find_all("p")):
        txt = p.get_text().strip()
        if txt in figure_placeholders:
            src, caption = figure_placeholders[txt]
            url = _upload_local_or_keep(src)
            p.replace_with(_make_figure_node(url, caption))

    # 5b. Replace code block / mermaid placeholders
    for p in list(soup.find_all("p")):
        txt = p.get_text().strip()
        if txt in code_blocks:
            lang, code = code_blocks[txt]
            if lang.lower() == "mermaid":
                try:
                    png_bytes = render_mermaid_to_png(code, cache_dir)
                    url = image_uploader(png_bytes, f"mermaid-{stats['mermaid']}.png")
                    stats["mermaid"] += 1
                    p.replace_with(_make_figure_node(url, ""))
                except Exception as exc:
                    print(f"  [warn] Mermaid 渲染失败，降级为代码块: {exc}")
                    frag = BeautifulSoup(_highlight_code(code, "mermaid"), "html.parser")
                    p.replace_with(frag)
            else:
                frag = BeautifulSoup(_highlight_code(code, lang), "html.parser")
                p.replace_with(frag)

    # 5c. Replace standard Markdown <img> tags (avoid duplicate caption if next <p> is already "*图 X · ...*")
    for img in list(soup.find_all("img")):
        src = str(img.get("src") or "")
        alt = str(img.get("alt") or "").strip()
        url = _upload_local_or_keep(src)
        parent = img.parent
        if parent and parent.name == "p" and len([c for c in parent.contents if str(c).strip()]) == 1:
            next_el = parent.find_next_sibling()
            has_following_caption = _is_caption_paragraph(next_el)
            caption_to_use = "" if has_following_caption else alt
            fig_node = _make_figure_node(url, caption_to_use)
            parent.replace_with(fig_node)
            if has_following_caption and isinstance(next_el, Tag):
                next_el["style"] = (
                    f"margin:0 0 18px; font-size:13px; line-height:1.65; "
                    f"color:{TEXT_MUTED}; text-align:center;"
                )
        else:
            img["src"] = url
            img["style"] = "max-width:100%; height:auto; border-radius:4px;"

    # 5d. Convert external links to bottom footnotes
    footnotes: list[tuple[str, str]] = []
    url_to_idx: dict[str, int] = {}

    for st_tag in list(soup.find_all("style")):
        st_tag.decompose()

    for fig in soup.find_all("figure"):
        fig["style"] = "margin:18px 0 14px; padding:0; text-align:center;"
        for fimg in fig.find_all("img"):
            fimg.attrs.pop("height", None)
            fimg["style"] = "max-width:100%; height:auto; display:block; margin:0 auto; border-radius:4px;"
    for fcap in soup.find_all("figcaption"):
        fcap["style"] = f"margin:8px 0 0; font-size:13px; line-height:1.6; color:{TEXT_MUTED}; text-align:center;"

    for a in list(soup.find_all("a")):
        if a.find("img") is not None:
            a.unwrap()
            continue
        href = str(a.get("href") or "").strip()
        label = a.get_text().strip() or href
        if not href.startswith(("http://", "https://")):
            a.replace_with(NavigableString(label))
            continue
        if href not in url_to_idx:
            footnotes.append((label, href))
            url_to_idx[href] = len(footnotes)
        idx = url_to_idx[href]
        span = soup.new_tag("span", style=f"color:{ACCENT}; border-bottom:1px solid #cbd5e1;")
        span.string = label
        sup = soup.new_tag("sup", style=f"color:{ACCENT_SOFT}; font-size:11px; margin-left:2px; font-weight:600;")
        sup.string = f"[{idx}]"
        a.replace_with(span)
        span.insert_after(sup)

    stats["footnotes"] = len(footnotes)

    # 5e. Apply inline CSS typography styles (explicit text-align:left prevents WeChat justify gaps!)
    for h1 in soup.find_all("h1"):
        h1["style"] = (
            f"font-size:21px; font-weight:700; color:{ACCENT}; margin:28px 0 14px; "
            f"line-height:1.4; padding-bottom:6px; border-bottom:1px solid {BORDER_COLOR}; text-align:left;"
        )
    for h2 in soup.find_all("h2"):
        h2["style"] = (
            f"font-size:18px; font-weight:700; color:{ACCENT}; margin:28px 0 14px; "
            f"line-height:1.45; padding-left:10px; border-left:4px solid {ACCENT}; text-align:left;"
        )
    for h3 in soup.find_all("h3"):
        h3["style"] = (
            f"font-size:16px; font-weight:700; color:{TEXT_MAIN}; margin:22px 0 10px; "
            f"line-height:1.5; text-align:left;"
        )
    for h4 in soup.find_all("h4"):
        h4["style"] = (
            f"font-size:15px; font-weight:700; color:{ACCENT_SOFT}; margin:18px 0 8px; "
            f"line-height:1.5; text-align:left;"
        )

    for p in soup.find_all("p"):
        if not p.get("style"):
            p["style"] = (
                f"margin:0 0 14px; font-size:15px; line-height:1.8; color:{TEXT_MAIN}; "
                f"letter-spacing:0.3px; text-align:left;"
            )

    for bq in soup.find_all("blockquote"):
        bq["style"] = (
            f"margin:16px 0; padding:12px 16px; background:{BG_SOFT}; "
            f"border-left:3px solid {ACCENT_SOFT}; border-radius:0 4px 4px 0; color:#475569; font-size:14px;"
        )
        for p in bq.find_all("p"):
            p["style"] = "margin:4px 0; font-size:14px; line-height:1.75; color:#475569; text-align:left;"

    for lst in soup.find_all(["ul", "ol"]):
        lst["style"] = f"margin:10px 0 16px; padding-left:24px; color:{TEXT_MAIN}; font-size:15px; line-height:1.8;"
        # Remove whitespace-only text nodes between <li> tags (WeChat turns them into empty ghost bullets!)
        for child in list(lst.contents):
            if isinstance(child, NavigableString) and not str(child).strip():
                child.extract()

    for li in soup.find_all("li"):
        li["style"] = "margin:6px 0; line-height:1.75; text-align:left;"
        # Unwrap direct <p> children so WeChat does not split list items into extra lines/bullets
        for p_child in list(li.find_all("p", recursive=False)):
            p_child.unwrap()
        # Strip leading/trailing whitespace nodes inside <li>
        while li.contents and isinstance(li.contents[0], NavigableString) and not str(li.contents[0]).strip():
            li.contents[0].extract()
        while li.contents and isinstance(li.contents[-1], NavigableString) and not str(li.contents[-1]).strip():
            li.contents[-1].extract()
        # Wrap contents in a single <section> so inline <span>/<strong> at start never triggers a line break
        inner_nodes = list(li.contents)
        sec = soup.new_tag(
            "section",
            style=f"margin:0; font-size:15px; line-height:1.75; color:{TEXT_MAIN}; text-align:left;",
        )
        for n in inner_nodes:
            sec.append(n.extract())
        li.append(sec)

    for hr in soup.find_all("hr"):
        hr["style"] = f"border:none; border-top:1px solid {BORDER_COLOR}; margin:24px 0;"

    for strong in soup.find_all("strong"):
        strong["style"] = "font-weight:700; color:#111827;"

    for code in soup.find_all("code"):
        if code.parent and code.parent.name == "pre":
            continue
        code["style"] = (
            "font-family:Menlo,Monaco,Consolas,monospace; font-size:13.5px; "
            "background:#f1f5f9; color:#0f172a; padding:2px 5px; border-radius:3px; margin:0 2px;"
        )

    for table in list(soup.find_all("table")):
        table["style"] = (
            f"width:100%; border-collapse:collapse; font-size:13.5px; line-height:1.6; "
            f"color:{TEXT_MAIN}; margin:0;"
        )
        for th in table.find_all("th"):
            th["style"] = (
                f"background:#f1f5f9; color:{ACCENT}; font-weight:700; "
                f"padding:8px 10px; border:1px solid {BORDER_COLOR}; text-align:left;"
            )
        for idx, tr in enumerate(table.find_all("tr")):
            bg = "#ffffff" if idx % 2 == 1 else "#fafcff"
            for td in tr.find_all("td"):
                td["style"] = f"padding:8px 10px; border:1px solid {BORDER_COLOR}; background:{bg};"
        for container in [table, *table.find_all(["thead", "tbody", "tr"])]:
            for child in list(container.contents):
                if isinstance(child, NavigableString) and not str(child).strip():
                    child.extract()
        wrapper = soup.new_tag("section", style="margin:16px 0; overflow-x:auto;")
        table.wrap(wrapper)

    # 5f. Split inline math into native HTML vs PNG image, pre-render PNGs concurrently
    resolved_inline_html: dict[str, str] = {}
    png_math_items: list[tuple[str, str, bool]] = []

    for token, (tex, is_display) in math_placeholders.items():
        if not is_display:
            native = try_inline_math_to_html(tex)
            if native is not None:
                resolved_inline_html[token] = native
                stats["formulas_inline_html"] += 1
                continue
        png_math_items.append((token, tex, is_display))

    unique_png_math = list({(tex, is_display) for _, tex, is_display in png_math_items})
    if unique_png_math:
        def _warm_math(item: tuple[str, bool]) -> None:
            try:
                render_latex_to_png(item[0], display=item[1], cache_dir=cache_dir)
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_warm_math, unique_png_math))

    final_body_html = str(soup)

    # Replace native HTML inline math
    for token, html_snippet in resolved_inline_html.items():
        final_body_html = final_body_html.replace(token, html_snippet)

    # Replace PNG-rendered display & complex inline math with explicit px width (2x retina downscale)
    for token, tex, is_display in png_math_items:
        try:
            png_bytes = render_latex_to_png(tex, display=is_display, cache_dir=cache_dir)
            w, h = _image_dimensions(png_bytes)
            url = image_uploader(png_bytes, f"math-{'d' if is_display else 'i'}-{len(tex)}.png")
            if is_display:
                stats["formulas_display"] += 1
                # 220 dpi PNG scaled to ~0.48x gives crisp retina display size matching 15px body text
                disp_w = max(40, min(620, int(round(w * 0.48))))
                replacement = (
                    f'<section style="margin:16px 0; padding:6px 4px; text-align:center; overflow-x:auto;">'
                    f'<img src="{url}" width="{disp_w}" '
                    f'style="width:{disp_w}px; max-width:100%; height:auto; display:inline-block; vertical-align:middle;" />'
                    f"</section>"
                )
                final_body_html = re.sub(
                    rf"<p[^>]*>\s*{re.escape(token)}\s*</p>",
                    lambda _m, r=replacement: r,
                    final_body_html,
                )
                final_body_html = final_body_html.replace(token, replacement)
            else:
                stats["formulas_inline_img"] += 1
                # 155 dpi PNG scaled to ~0.52x keeps complex inline formulas compact & aligned
                inl_w = max(14, min(320, int(round(w * 0.52))))
                replacement = (
                    f'<img src="{url}" width="{inl_w}" '
                    f'style="width:{inl_w}px; height:auto; vertical-align:middle; display:inline-block !important; margin:0 2px;" />'
                )
                final_body_html = final_body_html.replace(token, replacement)
        except Exception as exc:
            print(f"  [warn] 公式渲染失败 ({tex[:40]}): {exc}")
            fallback = f'<code style="background:#f1f5f9; padding:2px 4px; border-radius:3px;">{html.escape(tex)}</code>'
            final_body_html = final_body_html.replace(token, fallback)

    # 6. Append footnotes & footer card
    extras: list[str] = []
    if footnotes:
        items_html = []
        for i, (label, url) in enumerate(footnotes, start=1):
            items_html.append(
                f'<p style="margin:4px 0; font-size:12.5px; line-height:1.65; color:{TEXT_MUTED}; word-break:break-all; text-align:left;">'
                f'<span style="color:{ACCENT}; font-weight:600;">[{i}]</span> {html.escape(label)}：{html.escape(url)}'
                f"</p>"
            )
        extras.append(
            f'<section style="margin:28px 0 18px; padding-top:16px; border-top:1px dashed {BORDER_COLOR};">'
            f'<p style="margin:0 0 10px; font-size:14px; font-weight:700; color:{ACCENT}; text-align:left;">参考链接</p>'
            + "".join(items_html)
            + "</section>"
        )

    extras.append(
        f'<section style="margin:24px 0 8px; padding:14px 16px; background:{BG_SOFT}; '
        f'border-radius:6px; border:1px solid {BORDER_COLOR};">'
        f'<p style="margin:0 0 6px; font-size:13.5px; font-weight:700; color:{ACCENT}; text-align:left;">{html.escape(account_name)}</p>'
        f'<p style="margin:0; font-size:12.5px; line-height:1.65; color:{TEXT_MUTED}; word-break:break-all; text-align:left;">'
        f"本文同步自个人博客，完整交互式排版与公式请访问：{html.escape(blog_url)}"
        f"</p></section>"
    )

    header_html = ""
    if digest:
        header_html = (
            f'<section style="margin:0 0 20px; padding:12px 15px; background:{BG_SOFT}; '
            f'border-left:3px solid {ACCENT}; border-radius:0 4px 4px 0;">'
            f'<p style="margin:0; font-size:14px; line-height:1.75; color:#475569; text-align:left;">{html.escape(digest)}</p>'
            f"</section>"
        )

    full_html = (
        f'<section style="font-family:-apple-system,BlinkMacSystemFont,\'PingFang SC\',\'Hiragino Sans GB\',\'Microsoft YaHei\',sans-serif; '
        f'color:{TEXT_MAIN}; font-size:15px; line-height:1.8; padding:4px 2px; text-align:left;">'
        f"{header_html}{final_body_html}{''.join(extras)}"
        f"</section>"
    )

    if not digest:
        plain = re.sub(r"\s+", " ", BeautifulSoup(final_body_html, "html.parser").get_text()).strip()
        digest = plain[:110]

    return RenderedPost(
        source_path=post_path,
        title=title,
        date=date_val,
        digest=digest[:120],
        tags=tags,
        draft=draft,
        blog_url=blog_url,
        wechat_html=full_html,
        cover_candidate=cover_candidate,
        stats=stats,
    )


def make_data_uri_uploader() -> ImageUploader:
    def _upload(image_bytes: bytes, filename: str) -> str:
        mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
        b64 = base64.b64encode(image_bytes).decode("ascii")
        return f"data:{mime};base64,{b64}"

    return _upload
