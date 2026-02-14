"""
AI Gateway Client

Dedicated HTTP client for communicating with the AI Gateway service.
Handles:
    - Chat completions (OpenAI-compatible ``/api/v1/chat/completions``)
    - Embeddings (``/api/v1/embeddings``)
    - Health checks
    - Auth (JWT / API key) and retry logic
"""

from typing import List, Dict, Any, Optional

import httpx
import structlog

logger = structlog.get_logger("rag.gateway_client")


class GatewayClient:
    """
    Async HTTP client for the AI Gateway.

    Args:
        gateway_url: Base URL of the AI Gateway (e.g. ``http://localhost:8000``).
        api_key: API key or JWT token for authentication.
        default_model: Default model identifier to request.
        timeout: HTTP request timeout in seconds.
        max_retries: Number of retries on transient failures.
    """

    def __init__(
        self,
        gateway_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        self.gateway_url = gateway_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = timeout
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Headers
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Send a chat completion request to the AI Gateway.

        Returns the full OpenAI-compatible response dict.
        """
        model = model or self.default_model
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        url = f"{self.gateway_url}/api/v1/chat/completions"
        return await self._post(url, payload)

    async def generate_answer(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
    ) -> str:
        """
        Convenience method: send query + context to the gateway and return the
        assistant's text answer.
        """
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant. Answer the user's question based on "
                "the provided context. If the context doesn't contain enough "
                "information, say so clearly. Cite relevant sources when possible."
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ]

        response = await self.chat_completion(
            messages=messages,
            model=model,
            temperature=temperature,
        )

        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            logger.error("Unexpected gateway response shape", error=str(exc))
            return f"Error: unable to parse gateway response – {exc}"

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def create_embeddings(
        self,
        texts: List[str],
        model: str = "text-embedding-ada-002",
    ) -> List[List[float]]:
        """Request embeddings from the AI Gateway."""
        url = f"{self.gateway_url}/api/v1/embeddings"
        payload = {"input": texts, "model": model}
        data = await self._post(url, payload)
        return [item["embedding"] for item in data.get("data", [])]

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    async def health_check(self) -> Dict[str, Any]:
        """Ping the gateway's health endpoint."""
        url = f"{self.gateway_url}/health"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.get(url, headers=self._headers())
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                return {"status": "unreachable", "error": str(exc)}

    # ------------------------------------------------------------------
    # Internal HTTP helper
    # ------------------------------------------------------------------

    async def _post(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, json=payload, headers=self._headers())
                    resp.raise_for_status()
                    return resp.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise  # client error – don't retry
                last_exc = exc
                logger.warning(
                    "Gateway request failed, retrying",
                    url=url,
                    status=exc.response.status_code,
                    attempt=attempt,
                )
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                last_exc = exc
                logger.warning("Gateway unreachable, retrying", url=url, attempt=attempt)

        raise ConnectionError(f"Gateway request failed after {self.max_retries + 1} attempts: {last_exc}")
