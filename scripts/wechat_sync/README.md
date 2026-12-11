# Hugo 博客同步微信公众号草稿箱工具

将本仓库 `content/posts/` 下的 Hugo Markdown 文章自动渲染为微信公众号兼容排版（内联 CSS、LaTeX 公式转高清图、SVG/WebP/Mermaid 转 PNG、外链转文末脚注、自动生成 2.35:1 封面图），并推送到微信公众号 **草稿箱**。

## 首次配置

1. 复制环境变量模板：
   ```bash
   cp scripts/wechat_sync/.env.example scripts/wechat_sync/.env
   ```
2. 编辑 `scripts/wechat_sync/.env`，填入：
   - `WECHAT_APP_ID` / `WECHAT_APP_SECRET`（微信公众号后台 -> 设置与开发 -> 基本配置 / 开发接口管理）
   - `WECHAT_ACCOUNT_NAME`（你的公众号名称）
   - `WECHAT_AUTHOR`（作者名，最多 8 字）
3. 在微信公众号后台 -> **设置与开发 -> 基本配置 -> IP 白名单** 中添加本机出口 IP（可通过 `curl -s https://api.ipify.org` 查看）。

## 常用命令

```bash
# 查看全部文章及同步状态（new / modified / synced / draft）
./scripts/sync-wechat.sh --list

# 本地渲染预览（不调用微信 API，生成带“一键复制”按钮的 HTML）
./scripts/sync-wechat.sh fast --preview

# 同步指定文章到公众号草稿箱（支持路径、关键字或 --list 序号）
./scripts/sync-wechat.sh fast
./scripts/sync-wechat.sh content/posts/bcp/index.md

# 批量同步所有新增或已修改的非草稿文章（支持 --limit 限制篇数）
./scripts/sync-wechat.sh --all --limit 3
./scripts/sync-wechat.sh --all

# 强制重新同步 / 强制新建草稿（不覆盖旧草稿）
./scripts/sync-wechat.sh fast --force
./scripts/sync-wechat.sh fast --new
```
