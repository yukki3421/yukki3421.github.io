from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

ERRCODE_HINTS = {
    40001: "AppSecret 错误或 access_token 已失效，请检查 .env 中的 WECHAT_APP_ID / WECHAT_APP_SECRET。",
    40007: "无效的 media_id，请检查封面图素材是否已被删除。",
    40125: "无效的 AppSecret，请到公众号后台 -> 设置与开发 -> 开发接口管理 重新确认。",
    40164: "当前服务器出口 IP 未加入公众号 IP 白名单！请到公众号后台 -> 设置与开发 -> 基本配置 -> IP白名单 中添加本机 IP。",
    45009: "接口调用超过每日限额，请明天再试。",
    45002: "文章正文超出公众号长度限制。",
    45003: "文章标题超出公众号长度限制（最多 64 字）。",
    45004: "文章摘要超出公众号长度限制（最多 120 字）。",
    45007: "媒体文件大小超出限制。",
    48001: "当前账号无权调用该接口，请确认已开通开发者接口。",
}


class WeChatAPIError(RuntimeError):
    def __init__(self, errcode: int, errmsg: str):
        hint = ERRCODE_HINTS.get(errcode, "")
        msg = f"WeChat API error {errcode}: {errmsg}"
        if hint:
            msg += f"\n提示：{hint}"
        super().__init__(msg)
        self.errcode = errcode
        self.errmsg = errmsg


class WeChatClient:
    BASE_URL = "https://api.weixin.qq.com/cgi-bin"

    def __init__(self, app_id: str, app_secret: str, cache_dir: Path):
        self.app_id = app_id.strip()
        self.app_secret = app_secret.strip()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token_cache_path = self.cache_dir / "token.json"
        self.media_cache_path = self.cache_dir / "media_cache.json"
        self._media_cache: dict[str, Any] = self._load_json(
            self.media_cache_path, {"content_imgs": {}, "cover_media": {}}
        )

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return default
        return default

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _check_resp(resp: requests.Response) -> dict[str, Any]:
        resp.raise_for_status()
        data = resp.json()
        errcode = data.get("errcode", 0)
        if errcode not in (0, None):
            raise WeChatAPIError(int(errcode), str(data.get("errmsg", "unknown error")))
        return data

    def get_access_token(self, force_refresh: bool = False) -> str:
        if not force_refresh and self.token_cache_path.exists():
            cached = self._load_json(self.token_cache_path, {})
            if (
                cached.get("app_id") == self.app_id
                and cached.get("access_token")
                and time.time() < cached.get("expires_at", 0) - 180
            ):
                return cached["access_token"]

        resp = requests.get(
            f"{self.BASE_URL}/token",
            params={
                "grant_type": "client_credential",
                "appid": self.app_id,
                "secret": self.app_secret,
            },
            timeout=20,
        )
        data = self._check_resp(resp)
        token = data["access_token"]
        expires_in = int(data.get("expires_in", 7200))
        self._save_json(
            self.token_cache_path,
            {
                "app_id": self.app_id,
                "access_token": token,
                "expires_at": time.time() + expires_in,
            },
        )
        return token

    def upload_content_image(self, image_bytes: bytes, filename: str = "image.png") -> str:
        """Upload an image for use inside article HTML (returns mmbiz.qpic.cn URL)."""
        digest = hashlib.sha256(image_bytes).hexdigest()
        cache_key = f"{self.app_id}:{digest}"
        cached_url = self._media_cache.get("content_imgs", {}).get(cache_key)
        if cached_url:
            return cached_url

        token = self.get_access_token()
        mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
        resp = requests.post(
            f"{self.BASE_URL}/media/uploadimg",
            params={"access_token": token},
            files={"media": (filename, image_bytes, mime)},
            timeout=60,
        )
        data = self._check_resp(resp)
        url = data["url"]
        self._media_cache.setdefault("content_imgs", {})[cache_key] = url
        self._save_json(self.media_cache_path, self._media_cache)
        return url

    def upload_cover_image(self, image_bytes: bytes, filename: str = "cover.jpg") -> str:
        """Upload a permanent image material to use as draft thumb_media_id."""
        digest = hashlib.sha256(image_bytes).hexdigest()
        cache_key = f"{self.app_id}:{digest}"
        cached_id = self._media_cache.get("cover_media", {}).get(cache_key)
        if cached_id:
            return cached_id

        token = self.get_access_token()
        mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
        resp = requests.post(
            f"{self.BASE_URL}/material/add_material",
            params={"access_token": token, "type": "image"},
            files={"media": (filename, image_bytes, mime)},
            timeout=60,
        )
        data = self._check_resp(resp)
        media_id = data["media_id"]
        self._media_cache.setdefault("cover_media", {})[cache_key] = media_id
        self._save_json(self.media_cache_path, self._media_cache)
        return media_id

    def add_draft(self, article: dict[str, Any]) -> str:
        """Create a new draft in WeChat Draft Box and return its media_id."""
        token = self.get_access_token()
        payload = json.dumps({"articles": [article]}, ensure_ascii=False).encode("utf-8")
        resp = requests.post(
            f"{self.BASE_URL}/draft/add",
            params={"access_token": token},
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=60,
        )
        data = self._check_resp(resp)
        return data["media_id"]

    def update_draft(self, media_id: str, article: dict[str, Any], index: int = 0) -> None:
        """Update an existing draft in WeChat Draft Box."""
        token = self.get_access_token()
        payload = json.dumps(
            {"media_id": media_id, "index": index, "articles": article},
            ensure_ascii=False,
        ).encode("utf-8")
        resp = requests.post(
            f"{self.BASE_URL}/draft/update",
            params={"access_token": token},
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=60,
        )
        self._check_resp(resp)
