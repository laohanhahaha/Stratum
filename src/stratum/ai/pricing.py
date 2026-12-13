"""Built-in model catalog, pricing calculator, and model spec resolver."""

from __future__ import annotations

from .types import ApiType, CostBreakdown, ModelCost, ModelSpec, Usage

MODEL_CATALOG: dict[str, ModelSpec] = {
    # OpenAI (Chat Completions & Responses)
    "openai/gpt-4.1": ModelSpec(
        provider="openai",
        model_id="gpt-4.1",
        supports_images=True,
        api="openai-responses",
        context_window=1_047_576,
        max_output_tokens=32_768,
        cost=ModelCost(input=2.0, output=8.0, cache_read=0.5, cache_write=2.0),
    ),
    "openai/gpt-4.1-mini": ModelSpec(
        provider="openai",
        model_id="gpt-4.1-mini",
        supports_images=True,
        api="openai-responses",
        context_window=1_047_576,
        max_output_tokens=32_768,
        cost=ModelCost(input=0.4, output=1.6, cache_read=0.1, cache_write=0.4),
    ),
    "openai/gpt-4o": ModelSpec(
        provider="openai",
        model_id="gpt-4o",
        supports_images=True,
        api="openai-completions",
        context_window=128_000,
        max_output_tokens=16_384,
        cost=ModelCost(input=2.5, output=10.0, cache_read=1.25, cache_write=2.5),
    ),
    "deepseek/deepseek-flash": ModelSpec(
        provider="deepseek",
        model_id="deepseek-flash",
        api="openai-completions",
        context_window=1_000_000,
        max_output_tokens=16_384,
        base_url="https://api.deepseek.com/v1",
        supports_reasoning=True,
        cost=ModelCost(input=0.15, output=0.60, cache_read=0.003, cache_write=0.15),
    ),
    "deepseek/deepseek-v4-pro": ModelSpec(
        provider="deepseek",
        model_id="deepseek-v4-pro",
        api="openai-completions",
        context_window=1_000_000,
        max_output_tokens=16_384,
        base_url="https://api.deepseek.com/v1",
        supports_reasoning=True,
        cost=ModelCost(input=0.66, output=1.98, cache_read=0.022, cache_write=0.66),
    ),
    "deepseek/deepseek-chat": ModelSpec(
        provider="deepseek",
        model_id="deepseek-chat",
        api="openai-completions",
        context_window=128_000,
        max_output_tokens=8_192,
        base_url="https://api.deepseek.com/v1",
        cost=ModelCost(input=0.27, output=1.10, cache_read=0.07, cache_write=0.27),
    ),
    "deepseek/deepseek-reasoner": ModelSpec(
        provider="deepseek",
        model_id="deepseek-reasoner",
        api="openai-completions",
        context_window=128_000,
        max_output_tokens=8_192,
        base_url="https://api.deepseek.com/v1",
        supports_reasoning=True,
        cost=ModelCost(input=0.55, output=2.19, cache_read=0.14, cache_write=0.55),
    ),
    # Anthropic
    "anthropic/claude-sonnet-4-5": ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        supports_images=True,
        api="anthropic-messages",
        context_window=200_000,
        max_output_tokens=16_384,
        supports_reasoning=True,
        supports_cache_control=True,
        cost=ModelCost(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75),
    ),
    "anthropic/claude-haiku-4-5": ModelSpec(
        provider="anthropic",
        model_id="claude-haiku-4-5",
        supports_images=True,
        api="anthropic-messages",
        context_window=200_000,
        max_output_tokens=8_192,
        supports_cache_control=True,
        cost=ModelCost(input=0.8, output=4.0, cache_read=0.08, cache_write=1.0),
    ),
    # Google Gemini
    "google/gemini-2.5-pro": ModelSpec(
        provider="google",
        model_id="gemini-2.5-pro",
        input_modalities=frozenset({"text", "image", "audio", "video"}),
        api="google-genai",
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_reasoning=True,
        cost=ModelCost(input=1.25, output=10.0, cache_read=0.31, cache_write=1.25),
    ),
    "google/gemini-2.5-flash": ModelSpec(
        provider="google",
        model_id="gemini-2.5-flash",
        input_modalities=frozenset({"text", "image", "audio", "video"}),
        api="google-genai",
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_reasoning=True,
        cost=ModelCost(input=0.15, output=0.60, cache_read=0.0375, cache_write=0.15),
    ),
}


def compute_usage(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    reasoning_tokens: int = 0,
    cost_spec: ModelCost | None = None,
) -> Usage:
    """Build a normalized Usage with computed USD cost breakdown."""
    spec = cost_spec or ModelCost()
    breakdown = CostBreakdown(
        input=(input_tokens * spec.input) / 1_000_000,
        output=(output_tokens * spec.output) / 1_000_000,
        cache_read=(cache_read_tokens * spec.cache_read) / 1_000_000,
        cache_write=(cache_write_tokens * spec.cache_write) / 1_000_000,
    )
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        cost=breakdown,
    )


def resolve_model(
    model_key: str,
    *,
    api: ApiType | None = None,
    base_url: str | None = None,
) -> ModelSpec:
    """Resolve `provider/model_id` from catalog or synthesize a spec for custom endpoints."""
    if model_key in MODEL_CATALOG and api is None and base_url is None:
        return MODEL_CATALOG[model_key]

    if model_key in MODEL_CATALOG:
        base = MODEL_CATALOG[model_key]
        if base.provider == "deepseek" and api == "openai-responses" and base_url is None:
            base_url = "https://api.deepseek.com"
        return ModelSpec(
            provider=base.provider,
            model_id=base.model_id,
            api=api or base.api,
            context_window=base.context_window,
            max_output_tokens=base.max_output_tokens,
            cost=base.cost,
            base_url=base_url if base_url is not None else base.base_url,
            supports_reasoning=base.supports_reasoning,
            supports_cache_control=base.supports_cache_control,
            supports_images=base.supports_images,
            input_modalities=base.input_modalities if api in (None, base.api) else frozenset({"text"}),
        )

    provider, sep, model_id = model_key.partition("/")
    if not sep:
        provider, model_id = "openai", model_key

    inferred_api: ApiType
    if api is not None:
        inferred_api = api
    elif provider == "anthropic":
        inferred_api = "anthropic-messages"
    elif provider in ("google", "gemini"):
        inferred_api = "google-genai"
    elif provider == "faux":
        inferred_api = "faux"
    else:
        inferred_api = "openai-completions"

    return ModelSpec(
        provider=provider,
        model_id=model_id,
        api=inferred_api,
        base_url=base_url,
        supports_cache_control=(inferred_api == "anthropic-messages"),
    )
