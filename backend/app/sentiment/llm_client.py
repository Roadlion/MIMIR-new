# backend/app/sentiment/llm_client.py
import json
import time
import requests
import logging
from typing import Dict, Iterator, List, Optional
from ..config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

def _get_configured_providers(model: Optional[str] = None) -> List[Dict]:
    """Build ordered list of configured LLM providers (primary + fallbacks)."""
    providers = []

    if settings.deepseek_api_key:
        providers.append({
            "name": "DeepSeek",
            "api_key": settings.deepseek_api_key,
            "base_url": settings.deepseek_base_url,
            "model": model or settings.deepseek_model,
            "headers": {
                "Authorization": f"Bearer {settings.deepseek_api_key}",
                "Content-Type": "application/json"
            }
        })

    if settings.groq_api_key:
        providers.append({
            "name": "Groq",
            "api_key": settings.groq_api_key,
            "base_url": settings.groq_base_url,
            "model": settings.groq_model,
            "headers": {
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json"
            }
        })

    if settings.nvidia_api_key:
        providers.append({
            "name": "NVIDIA NIM",
            "api_key": settings.nvidia_api_key,
            "base_url": settings.nvidia_base_url,
            "model": settings.nvidia_model,
            "headers": {
                "Authorization": f"Bearer {settings.nvidia_api_key}",
                "Content-Type": "application/json"
            }
        })

    if settings.openrouter_api_key:
        providers.append({
            "name": "OpenRouter",
            "api_key": settings.openrouter_api_key,
            "base_url": settings.openrouter_base_url,
            "model": settings.openrouter_model,
            "headers": {
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/Roadlion/MIMIR-new",
                "X-Title": "MIMIR"
            }
        })

    if not providers:
        raise ValueError("No LLM provider keys (DeepSeek, Groq, NVIDIA, OpenRouter) configured in environment.")
    return providers


def _build_payload(
    provider: Dict,
    messages: List[Dict[str, str]],
    temperature: float,
    response_format: Optional[Dict],
    tools: Optional[List[Dict]],
    disable_thinking: bool,
    stream: bool = False,
    max_tokens: Optional[int] = None
) -> Dict:
    payload: Dict = {
        "model": provider["model"],
        "messages": messages,
        "temperature": temperature
    }
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)
    if tools:
        payload["tools"] = tools
    if response_format:
        payload["response_format"] = response_format
    if disable_thinking and provider["name"] == "DeepSeek":
        payload["thinking"] = {"type": "disabled"}
    if stream:
        payload["stream"] = True
        if provider["name"] in ("DeepSeek", "Groq", "OpenRouter"):
            payload["stream_options"] = {"include_usage": True}
    return payload


def send_chat_completion(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    response_format: Optional[Dict] = None,
    tools: Optional[List[Dict]] = None,
    return_full_message: bool = False,
    timeout: int = 60,
    disable_thinking: bool = False,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None
) -> str:
    """
    Unified LLM router that sends chat completion requests to DeepSeek,
    with cascading fallbacks to Groq, NVIDIA NIM, and OpenRouter if
    servers are down or keys are not provided.
    """
    providers = _get_configured_providers(model=model)
    last_error = None
    max_retries_per_provider = 3

    for provider in providers:
        logger.info(f"Attempting chat completion via {provider['name']} using model {provider['model']}...")
        payload = _build_payload(
            provider, messages, temperature, response_format, tools, disable_thinking, stream=False, max_tokens=max_tokens
        )

        for attempt in range(max_retries_per_provider):
            try:
                url = f"{provider['base_url']}/chat/completions"
                # Add Connection: close to avoid TCP socket resets (WinError 10054) on stale keep-alive connections
                headers = dict(provider["headers"])
                headers["Connection"] = "close"

                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                    verify=False
                )

                if resp.status_code == 400 and "thinking" in payload:
                    logger.warning(f"[LLM Router] {provider['name']} rejected 'thinking' parameter; retrying without it.")
                    payload = dict(payload)
                    payload.pop("thinking", None)
                    resp = requests.post(url, headers=headers, json=payload, timeout=timeout, verify=False)

                # If invalid API key (401) or forbidden (403), skip retries for this provider
                if resp.status_code in (401, 403):
                    logger.warning(f"[LLM Router] {provider['name']} returned error status {resp.status_code}: {resp.text[:150]}. Invalid or expired API Key.")
                    last_error = f"{provider['name']} status {resp.status_code}: {resp.text[:150]}"
                    break

                # If rate limit or server error, log and raise to trigger attempt retry
                if resp.status_code != 200:
                    logger.warning(f"[LLM Router] {provider['name']} returned error status {resp.status_code} (Attempt {attempt + 1}/{max_retries_per_provider}): {resp.text[:150]}")
                    resp.raise_for_status()

                data = resp.json()
                message = data["choices"][0]["message"]
                content = message.get("content", "")

                # Log token usage and cost
                try:
                    usage = data.get("usage", {})
                    prompt_t = usage.get("prompt_tokens", 0)
                    completion_t = usage.get("completion_tokens", 0)
                    if prompt_t > 0 or completion_t > 0:
                        log_api_cost(provider["name"], prompt_t, completion_t)
                except Exception as ex:
                    logger.warning(f"Failed to log API cost details: {ex}")

                # Log successful provider and exit fallback loop
                logger.info(f"[SUCCESS] Completion received from {provider['name']}.")
                if return_full_message:
                    return message
                return content

            except Exception as e:
                logger.warning(f"[LLM Router] Attempt {attempt + 1}/{max_retries_per_provider} failed for {provider['name']}: {str(e)}")
                last_error = e
                if attempt < max_retries_per_provider - 1:
                    time.sleep(1.0 * (attempt + 1))
                else:
                    logger.warning(f"[LLM Router] Exhausted retries for provider {provider['name']}. Moving to next fallback provider.")

    raise RuntimeError(f"All configured LLM providers failed. Last error: {str(last_error)}")


def stream_chat_completion(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    response_format: Optional[Dict] = None,
    tools: Optional[List[Dict]] = None,
    timeout: int = 60,
    disable_thinking: bool = False,
    max_tokens: Optional[int] = None
) -> Iterator[str]:
    """
    Streaming variant of send_chat_completion yielding text delta chunks as they arrive.
    Falls back across providers only if streaming fails before any content chunk is emitted.
    """
    providers = _get_configured_providers()
    last_error = None
    max_retries_per_provider = 2

    for provider in providers:
        logger.info(f"Attempting streaming completion via {provider['name']} using model {provider['model']}...")
        payload = _build_payload(
            provider, messages, temperature, response_format, tools, disable_thinking, stream=True, max_tokens=max_tokens
        )

        for attempt in range(max_retries_per_provider):
            emitted_any = False
            try:
                url = f"{provider['base_url']}/chat/completions"
                headers = dict(provider["headers"])
                headers["Connection"] = "close"

                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=timeout,
                    verify=False
                )
                try:
                    if resp.status_code == 400 and ("thinking" in payload or "stream_options" in payload):
                        payload = dict(payload)
                        payload.pop("thinking", None)
                        payload.pop("stream_options", None)
                        resp.close()
                        resp = requests.post(
                            url, headers=headers, json=payload, stream=True, timeout=timeout, verify=False
                        )

                    if resp.status_code in (401, 403):
                        last_error = f"{provider['name']} status {resp.status_code}: {resp.text[:150]}"
                        break

                    if resp.status_code != 200:
                        logger.warning(f"[LLM Router] Stream {provider['name']} returned {resp.status_code}: {resp.text[:150]}")
                        resp.raise_for_status()

                    usage_logged = False
                    for line in resp.iter_lines(chunk_size=1, decode_unicode=True):
                        if not line or not line.startswith("data: "):
                            continue
                        raw_data = line[6:].strip()
                        if raw_data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue

                        usage = chunk.get("usage")
                        if usage and not usage_logged:
                            prompt_t = usage.get("prompt_tokens", 0)
                            completion_t = usage.get("completion_tokens", 0)
                            if prompt_t > 0 or completion_t > 0:
                                usage_logged = True
                                log_api_cost(provider["name"], prompt_t, completion_t)

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text_piece = delta.get("content")
                        if text_piece:
                            emitted_any = True
                            yield text_piece

                    if emitted_any:
                        logger.info(f"[SUCCESS] Streaming completion finished from {provider['name']}.")
                        return
                    raise RuntimeError(f"Empty stream returned by {provider['name']}")
                finally:
                    resp.close()

            except Exception as e:
                logger.warning(f"[LLM Router] Stream attempt {attempt + 1}/{max_retries_per_provider} failed for {provider['name']}: {e}")
                last_error = e
                if emitted_any:
                    # Do not mix partial output from two providers; propagate after partial emit
                    raise RuntimeError(f"Stream interrupted mid-response from {provider['name']}: {e}") from e
                if attempt < max_retries_per_provider - 1:
                    time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"All configured LLM providers failed during streaming. Last error: {last_error}")

def log_api_cost(service_name: str, prompt_tokens: int, completion_tokens: int):
    try:
        from ..database import get_db_connection
        # Rates per token in USD
        # Deepseek V3 rates: $0.14/1M input, $0.28/1M output
        # Others fallback rates: $0.50/1M input, $1.50/1M output
        name_lower = service_name.lower()
        if "deepseek" in name_lower:
            cost_usd = (prompt_tokens * 0.14 / 1000000.0) + (completion_tokens * 0.28 / 1000000.0)
        elif "groq" in name_lower:
            cost_usd = (prompt_tokens * 0.59 / 1000000.0) + (completion_tokens * 0.79 / 1000000.0)
        else:
            cost_usd = (prompt_tokens * 0.50 / 1000000.0) + (completion_tokens * 1.50 / 1000000.0)

        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(f"""
            INSERT INTO {settings.mimir_schema}.mimir_api_cost_ledger (
                service_name, tokens_prompt, tokens_completion, cost_usd, item_count
            ) VALUES (%s, %s, %s, %s, 1)
        """, (service_name, prompt_tokens, completion_tokens, cost_usd))
        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"[COST_LEDGER] Logged {service_name} call: prompt={prompt_tokens}, comp={completion_tokens}, cost=${cost_usd:.6f}")
    except Exception as e:
        logger.warning(f"Failed to write API cost log: {e}")
