"""Connection-local provider catalog. Browser profiles contain no credentials."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stratum.ai.pricing import MODEL_CATALOG
from stratum.ai.registry import DEFAULT_REGISTRY
from stratum.ai.types import LLMRequest, ModelSpec, UserMessage
from stratum.web_workspace import WorkspaceError

ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Model(Config):
    id: str = Field(min_length=1, max_length=200)
    window: int = Field(default=128000, ge=16384, le=1048576)
    output: int = Field(default=8192, ge=1, le=1048576)
    reasoning: bool = False
    images: bool = False


class Profile(Config):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=64)
    api: Literal["openai-completions", "openai-responses", "anthropic-messages", "google-genai"]
    url: str = Field(min_length=1, max_length=1024)
    anonymous: bool = False
    models: list[Model] = Field(max_length=128)

    @property
    def provider(self) -> str:
        # Changing protocol or destination invalidates all keys for this profile.
        identity = json.dumps([self.id, self.api, self.url, self.anonymous])
        return "custom-" + hashlib.sha256(identity.encode()).hexdigest()[:20]

    @classmethod
    def parse(cls, raw: Any) -> Profile:
        try:
            profile = cls.model_validate(raw)
            url = httpx.URL(profile.url)
        except (ValidationError, httpx.InvalidURL) as exc:
            raise WorkspaceError("请检查服务名称、地址、协议和模型参数。") from exc
        local = url.host in {"localhost", "127.0.0.1", "::1"}
        if not url.host or (url.scheme != "https" and not (url.scheme == "http" and local)):
            raise WorkspaceError("请使用 HTTPS 地址。本机回环地址也支持 HTTP。")
        if (
            url.userinfo
            or any(c in profile.url for c in "?#\\@")
            or any(c.isspace() for c in profile.url)
        ):
            raise WorkspaceError("基础地址不能包含账号、查询参数、片段或空白。")
        profile.url = str(url).rstrip("/")
        if profile.url.endswith(("/chat/completions", "/responses", "/messages", "/models")):
            raise WorkspaceError("请填写基础地址。请求路径由协议适配器添加。")
        if profile.api == "anthropic-messages":
            profile.url = profile.url.removesuffix("/v1")
        if profile.anonymous and not (local and profile.api.startswith("openai-")):
            raise WorkspaceError("免密仅适用于本机 OpenAI 兼容服务。")
        seen = set()
        for model in profile.models:
            if (
                model.id in seen
                or not re.fullmatch(r"[\w.:@+/-]+", model.id)
                or any(p in {"", ".", ".."} for p in model.id.split("/"))
            ):
                raise WorkspaceError("模型 ID 无效或重复。")
            if model.output >= model.window:
                raise WorkspaceError("最大输出必须小于上下文窗口。")
            seen.add(model.id)
        return profile

    def specs(self) -> list[ModelSpec]:
        return [
            ModelSpec(
                provider=self.provider,
                model_id=m.id,
                api=self.api,
                base_url=self.url,
                context_window=m.window,
                max_output_tokens=m.output,
                supports_reasoning=m.reasoning,
                supports_images=m.images,
                supports_cache_control=self.api == "anthropic-messages",
            )
            for m in self.models
        ]


def credential(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) > 4096
        or (value and not re.fullmatch(r"[!-~]+", value))
    ):
        raise WorkspaceError("密钥不能包含空白或非 ASCII 字符。")
    return value


def failure(message: str) -> WorkspaceError:
    code = re.search(r"HTTP (\d{3})", message)
    if code:
        reason = {
            "401": "请检查密钥",
            "403": "请检查模型权限",
            "404": "请检查地址和模型 ID",
            "429": "请检查限流和额度",
        }.get(code[1], "请检查服务和协议配置")
        return WorkspaceError(f"HTTP {code[1]} · {reason}。")
    return WorkspaceError("服务未返回有效的流式回复。请检查地址、协议和模型 ID。")


class Providers:
    def __init__(self):
        self.profiles: dict[str, Profile] = {}
        self.models = dict(MODEL_CATALOG)
        self.credentials: dict[str, str] = {}

    def catalog(self) -> list[dict[str, Any]]:
        rows = []
        for spec in self.models.values():
            p = self.profiles.get(spec.provider)
            env = ENV_KEYS.get(spec.provider, "")
            configured = bool(
                env
                and (os.getenv(env) or (spec.provider == "google" and os.getenv("GOOGLE_API_KEY")))
            )
            temporary = spec.provider in self.credentials
            rows.append(
                dict(
                    key=spec.key,
                    provider=spec.provider,
                    modelId=spec.model_id,
                    env=env,
                    profile=p.id if p else None,
                    label=p.name if p else spec.provider,
                    configured=configured,
                    temporary=temporary,
                    ready=bool(configured or temporary or (p and p.anonymous)),
                    window=spec.context_window,
                    api=spec.api,
                    reasoning=spec.supports_reasoning,
                    output=spec.max_output_tokens,
                    images=spec.supports_images,
                )
            )
        return rows

    def replace(self, raw: Any, *, key_for: str | None = None, value: Any = "") -> dict[str, Any]:
        if not isinstance(raw, list) or len(raw) > 24:
            raise WorkspaceError("每个项目最多可配置 24 个自定义服务。")
        profiles = [Profile.parse(item) for item in raw]
        if len({p.id for p in profiles}) != len(profiles) or len(
            {p.name.casefold() for p in profiles}
        ) != len(profiles):
            raise WorkspaceError("服务名称或标识重复。")
        if any(not p.models for p in profiles):
            raise WorkspaceError("每个服务至少需要一个模型。")
        credentials = {
            k: v
            for k, v in self.credentials.items()
            if k in ENV_KEYS or any(p.provider == k for p in profiles)
        }
        if key_for is not None:
            profile = next((p for p in profiles if p.id == key_for), None)
            if not profile or profile.anonymous or not credential(value):
                raise WorkspaceError("请检查服务和临时密钥。")
            credentials[profile.provider] = value
        self.credentials = credentials
        self.profiles = {p.provider: p for p in profiles}
        self.models = {**MODEL_CATALOG, **{m.key: m for p in profiles for m in p.specs()}}
        return dict(profiles=[p.model_dump() for p in profiles], models=self.catalog())

    def key(self, spec: ModelSpec) -> str | None:
        p = self.profiles.get(spec.provider)
        if p and p.anonymous:
            return ""
        value = self.credentials.get(spec.provider)
        if p and not value:
            raise WorkspaceError("请为该自定义服务设置临时密钥。")
        return value

    async def probe(self, model: str) -> dict[str, int]:
        spec = self.models[model]
        if not any(row["ready"] and row["key"] == model for row in self.catalog()):
            raise WorkspaceError("请先配置密钥。")
        request = LLMRequest(
            model=spec,
            messages=[UserMessage("Reply with OK.")],
            cache_retention="none",
            max_output_tokens=min(spec.max_output_tokens, 64),
        )
        start = time.monotonic()
        stream = DEFAULT_REGISTRY.stream(request, api_key=self.key(spec))
        try:
            async with asyncio.timeout(25):
                reply = await stream.result()
        except TimeoutError as exc:
            raise WorkspaceError("连接测试超时。") from exc
        except Exception as exc:
            raise WorkspaceError("连接失败。请检查服务地址及协议。") from exc
        finally:
            await stream.aclose()
        if reply.stop_reason in ("error", "aborted") or not (
            reply.text.strip() or reply.thinking.strip()
        ):
            raise failure(reply.error_message or "")
        return dict(ms=round((time.monotonic() - start) * 1000))

    async def discover(self, raw: Any, value: Any) -> list[str]:
        p = Profile.parse(raw)
        if not p.api.startswith("openai-"):
            raise WorkspaceError("当前协议请手动填写模型 ID。")
        key = credential(value) or self.credentials.get(p.provider)
        if not key and not p.anonymous:
            raise WorkspaceError("请先填写密钥。")
        headers = {} if p.anonymous else {"Authorization": f"Bearer {key}"}
        try:
            async with (
                asyncio.timeout(12),
                httpx.AsyncClient() as client,
                client.stream("GET", p.url + "/models", headers=headers) as response,
            ):
                if response.status_code != 200:
                    raise failure(f"HTTP {response.status_code}")
                payload = bytearray()
                async for chunk in response.aiter_bytes():
                    payload.extend(chunk)
                    if len(payload) > 2_000_000:
                        raise WorkspaceError("模型列表过大。请手动添加模型。")
                items = json.loads(payload)["data"]
                ids = sorted(
                    {
                        item["id"]
                        for item in items
                        if isinstance(item.get("id"), str) and 0 < len(item["id"]) <= 200
                    }
                )
                if not ids:
                    raise WorkspaceError("未找到可用模型。请手动填写模型 ID。")
                return ids[:2000]
        except (
            httpx.HTTPError,
            TimeoutError,
            ValueError,
            AttributeError,
            KeyError,
            TypeError,
        ) as exc:
            raise WorkspaceError("无法获取模型列表。请检查地址或手动填写模型 ID。") from exc
