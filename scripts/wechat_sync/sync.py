#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from media_utils import build_cover_image
from renderer import make_data_uri_uploader, parse_frontmatter, read_markdown_text, render_post_to_wechat
from wechat_api import WeChatAPIError, WeChatClient

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
POSTS_ROOT = REPO_ROOT / "content" / "posts"
CACHE_DIR = SCRIPT_DIR / ".cache"
PREVIEW_DIR = SCRIPT_DIR / "preview"
STATE_PATH = SCRIPT_DIR / "sync_state.json"


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {"posts": {}}
    return {"posts": {}}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def discover_posts() -> list[Path]:
    posts = [
        p
        for p in POSTS_ROOT.rglob("*.md")
        if p.name != "_index.md"
    ]
    def _sort_key(p: Path) -> tuple[str, str]:
        meta, _ = parse_frontmatter(read_markdown_text(p))
        return (str(meta.get("date") or ""), p.as_posix())
    posts.sort(key=_sort_key, reverse=True)
    return posts


def resolve_targets(args_targets: list[str], all_posts: list[Path]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for t in args_targets:
        # Support 1-based index from --list
        if t.isdigit():
            idx = int(t) - 1
            if 0 <= idx < len(all_posts):
                p = all_posts[idx]
                if p not in seen:
                    resolved.append(p)
                    seen.add(p)
                continue
        # Direct path
        cand = Path(t)
        if not cand.is_absolute():
            cand = (REPO_ROOT / cand).resolve()
        if cand.exists() and cand.is_file():
            if cand not in seen:
                resolved.append(cand)
                seen.add(cand)
            continue
        # Substring match on relative path
        matches = [p for p in all_posts if t.lower() in p.relative_to(REPO_ROOT).as_posix().lower()]
        if len(matches) == 1:
            if matches[0] not in seen:
                resolved.append(matches[0])
                seen.add(matches[0])
        elif len(matches) > 1:
            print(f"[error] 关键字 '{t}' 匹配到多篇文章，请指定更精确的路径：")
            for m in matches:
                print(f"  - {m.relative_to(REPO_ROOT).as_posix()}")
            sys.exit(1)
        else:
            print(f"[error] 未找到文章：{t}")
            sys.exit(1)
    return resolved


def write_preview_html(
    slug: str,
    title: str,
    digest: str,
    wechat_html: str,
    cover_bytes: bytes,
) -> Path:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    cover_b64 = base64.b64encode(cover_bytes).decode("ascii")
    out_path = PREVIEW_DIR / f"{slug}.html"
    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)} - 公众号排版预览</title>
<style>
  body {{ margin: 0; background: #eef2f6; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; }}
  .toolbar {{ position: sticky; top: 0; z-index: 99; background: #111827; color: #f8fafc; padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
  .toolbar button {{ background: #2563eb; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  .toolbar button:hover {{ background: #1d4ed8; }}
  .shell {{ max-width: 677px; margin: 24px auto 48px; background: #fff; border-radius: 8px; box-shadow: 0 4px 24px rgba(15,23,42,0.08); overflow: hidden; }}
  .cover img {{ width: 100%; display: block; }}
  .meta {{ padding: 20px 24px 0; }}
  .meta h1 {{ margin: 0 0 8px; font-size: 22px; line-height: 1.4; color: #111827; }}
  .meta .digest {{ margin: 0 0 12px; font-size: 13px; color: #6b7280; }}
  #wechat-content {{ padding: 12px 24px 28px; }}
</style>
</head>
<body>
  <div class="toolbar">
    <span>公众号排版预览（677px 微信阅读宽度）</span>
    <div>
      <button onclick="copyArticle()">一键复制正文（可直接粘贴到公众号编辑器）</button>
    </div>
  </div>
  <div class="shell">
    <div class="cover"><img src="data:image/jpeg;base64,{cover_b64}" alt="封面图" /></div>
    <div class="meta">
      <h1>{html.escape(title)}</h1>
      <p class="digest">摘要：{html.escape(digest)}</p>
    </div>
    <div id="wechat-content">{wechat_html}</div>
  </div>
  <script>
    function copyArticle() {{
      const el = document.getElementById('wechat-content');
      const range = document.createRange();
      range.selectNodeContents(el);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.execCommand('copy');
      sel.removeAllRanges();
      alert('已复制排版后的正文！可直接到微信公众号后台编辑器中 Ctrl+V 粘贴。');
    }}
  </script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    return out_path


def cmd_list(all_posts: list[Path], state: dict) -> None:
    synced_map = state.get("posts", {})
    print(f"共找到 {len(all_posts)} 篇文章（仓库：{REPO_ROOT}）：\n")
    for idx, p in enumerate(all_posts, start=1):
        rel = p.relative_to(REPO_ROOT).as_posix()
        meta, _ = parse_frontmatter(read_markdown_text(p))
        title = str(meta.get("title") or p.stem)
        date_s = str(meta.get("date") or "----------")[:10]
        is_draft = bool(meta.get("draft", False))
        cur_hash = file_hash(p)
        rec = synced_map.get(rel)
        if is_draft:
            status = "draft   "
        elif not rec:
            status = "new     "
        elif rec.get("hash") != cur_hash:
            status = "modified"
        else:
            status = "synced  "
        print(f"  {idx:2d}. [{status}] {date_s} | {title}")
        print(f"      {rel}")


def main() -> None:
    load_dotenv(SCRIPT_DIR / ".env")

    parser = argparse.ArgumentParser(
        description="将 Hugo 博客文章渲染并同步到微信公众号草稿箱"
    )
    parser.add_argument("targets", nargs="*", help="文章路径、序号（--list 中的编号）或路径关键字")
    parser.add_argument("--list", action="store_true", help="列出所有文章及同步状态")
    parser.add_argument("--all", action="store_true", help="批量同步所有新增或已修改的非草稿文章")
    parser.add_argument("--limit", type=int, default=0, help="配合 --all 使用，限制本次最多同步 N 篇")
    parser.add_argument("--force", action="store_true", help="即使文章未修改也强制重新同步")
    parser.add_argument("--new", action="store_true", help="强制创建新草稿（不更新已有草稿 media_id）")
    parser.add_argument("--preview", action="store_true", help="仅本地渲染 HTML 预览文件，不调用微信 API")
    parser.add_argument("--cover", default="", help="手动指定封面图片路径（覆盖自动封面）")
    parser.add_argument("--author", default=os.getenv("WECHAT_AUTHOR", "Yukki"), help="公众号文章作者名（最多 8 字）")
    parser.add_argument(
        "--account-name",
        default=os.getenv("WECHAT_ACCOUNT_NAME", "具身格物"),
        help="公众号名称（用于封面默认卡片和文末署名）",
    )
    args = parser.parse_args()

    all_posts = discover_posts()
    state = load_state()

    if args.list:
        cmd_list(all_posts, state)
        return

    if args.all:
        targets = []
        synced_map = state.get("posts", {})
        for p in all_posts:
            meta, _ = parse_frontmatter(read_markdown_text(p))
            if meta.get("draft", False):
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            rec = synced_map.get(rel)
            if not args.force and rec and rec.get("hash") == file_hash(p):
                continue
            targets.append(p)
        if args.limit > 0:
            targets = targets[: args.limit]
        if not targets:
            print("所有非草稿文章均已是最新同步状态（如需重推请加 --force）。")
            return
    elif args.targets:
        targets = resolve_targets(args.targets, all_posts)
    else:
        parser.print_help()
        return

    client: WeChatClient | None = None
    if not args.preview:
        app_id = os.getenv("WECHAT_APP_ID", "").strip()
        app_secret = os.getenv("WECHAT_APP_SECRET", "").strip()
        if not app_id or not app_secret:
            print(
                "[error] 缺少 WECHAT_APP_ID 或 WECHAT_APP_SECRET。\n"
                f"请先复制 {SCRIPT_DIR / '.env.example'} 为 {SCRIPT_DIR / '.env'} 并填入公众号凭证。\n"
                "（如果只想先看本地排版效果，可以加上 --preview 参数）"
            )
            sys.exit(1)
        client = WeChatClient(app_id=app_id, app_secret=app_secret, cache_dir=CACHE_DIR)

    base_url = os.getenv("BLOG_BASE_URL", "https://yukki3421.github.io/")
    need_open_comment = int(os.getenv("WECHAT_OPEN_COMMENT", "1"))
    only_fans_can_comment = int(os.getenv("WECHAT_FANS_ONLY_COMMENT", "0"))

    for i, post_path in enumerate(targets, start=1):
        rel = post_path.relative_to(REPO_ROOT).as_posix()
        print(f"\n[{i}/{len(targets)}] 处理文章：{rel}")

        uploader = make_data_uri_uploader() if args.preview else client.upload_content_image
        rendered = render_post_to_wechat(
            post_path=post_path,
            repo_root=REPO_ROOT,
            cache_dir=CACHE_DIR,
            image_uploader=uploader,
            account_name=args.account_name,
            base_url=base_url,
        )

        cover_bytes, cover_fname = build_cover_image(
            source_path=Path(args.cover).resolve() if args.cover else rendered.cover_candidate,
            title=rendered.title,
            account_name=args.account_name,
            subtitle=rendered.digest,
            tags=rendered.tags,
        )

        st = rendered.stats
        print(
            f"  标题：{rendered.title}\n"
            f"  统计：配图 {st['images']} 张 | 行间公式 {st['formulas_display']} | "
            f"行内公式 {st['formulas_inline_html']}(文字)+{st['formulas_inline_img']}(图) | Mermaid {st['mermaid']} | 脚注 {st['footnotes']}"
        )

        if args.preview:
            slug = rel.replace("content/posts/", "").replace("/index.md", "").replace(".md", "").replace("/", "__")
            out_path = write_preview_html(slug, rendered.title, rendered.digest, rendered.wechat_html, cover_bytes)
            print(f"  [preview] 已生成本地预览：{out_path}")
            continue

        assert client is not None
        try:
            thumb_media_id = client.upload_cover_image(cover_bytes, filename=cover_fname)
            safe_title = rendered.title[:64]
            if len(rendered.title) > 64:
                print(f"  [warn] 标题超过 64 字，已截断为：{safe_title}")

            article = {
                "title": safe_title,
                "author": args.author[:8],
                "digest": rendered.digest[:120],
                "content": rendered.wechat_html,
                "content_source_url": rendered.blog_url,
                "thumb_media_id": thumb_media_id,
                "need_open_comment": need_open_comment,
                "only_fans_can_comment": only_fans_can_comment,
            }

            existing = state.get("posts", {}).get(rel)
            if existing and existing.get("media_id") and not args.new:
                media_id = existing["media_id"]
                try:
                    client.update_draft(media_id, article)
                    action = "已更新草稿"
                except WeChatAPIError as exc:
                    # If user deleted the old draft in WeChat MP backend, create a new one automatically
                    if exc.errcode in (40007, 48002, 53402):
                        media_id = client.add_draft(article)
                        action = "旧草稿已不存在，已新建草稿"
                    else:
                        raise
            else:
                media_id = client.add_draft(article)
                action = "已新建草稿"

            state.setdefault("posts", {})[rel] = {
                "media_id": media_id,
                "hash": file_hash(post_path),
                "title": rendered.title,
                "blog_url": rendered.blog_url,
                "synced_at": datetime.now().isoformat(timespec="seconds"),
            }
            save_state(state)
            print(f"  [ok] {action}！media_id={media_id}")
        except WeChatAPIError as exc:
            print(f"  [error] 同步失败：{exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()
