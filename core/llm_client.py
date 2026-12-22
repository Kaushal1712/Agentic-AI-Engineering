
import time
import logging
from typing import TypeVar, Iterator

import ollama
import httpx

from pydantic import BaseModel, Field

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
    before_sleep_log
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ----------------------------------------
# Configuration
# ----------------------------------------

class LLMConfig(BaseModel):

    model: str = "qwen2.5:7b"
    host: str = "http://localhost:11434"

    temperature: float = Field(
        default=0.2, ge=0, le=2
    )

    timeout: float = Field(default=30.0, gt=0)
    max_tokens: int = Field(default=1024, gt=0)


# ----------------------------------------
# Standard response format
# ----------------------------------------

class LLMResponse(BaseModel):

    content: str
    model: str

    input_tokens: int = 0
    output_tokens: int = 0

    latency: float = 0.0
    tokens_per_second: float = 0.0

    @property
    def total_tokens(self) -> int:

        return self.input_tokens + self.output_tokens


# ----------------------------------------
# Retry policy
# ----------------------------------------

def is_retryable(error: BaseException) -> bool:

    if isinstance(
        error,
        (ConnectionError, httpx.TransportError)
    ):
        return True

    if isinstance(error, ollama.ResponseError):

        return error.status_code in {
            408, 429, 500, 502, 503, 504
        }

    return False


def retry_policy(func):

    return retry(
        stop=stop_after_attempt(3),

        wait=wait_random_exponential(
            multiplier=1,
            min=1,
            max=8
        ),

        retry=retry_if_exception(is_retryable),

        before_sleep=before_sleep_log(
            logger,
            logging.WARNING
        ),

        reraise=True

    )(func)


# ----------------------------------------
# Reusable LLM client
# ----------------------------------------

class LLMClient:

    def __init__(self, config: LLMConfig | None = None):

        self.config = config or LLMConfig()

        self.client = ollama.Client(
            host=self.config.host,
            timeout=self.config.timeout
        )

        self.async_client = ollama.AsyncClient(
            host=self.config.host,
            timeout=self.config.timeout
        )


    def _options(self) -> dict:

        return {
            "temperature": self.config.temperature,
            "num_predict": self.config.max_tokens
        }


    def _build_response(
        self,
        response,
        start_time: float
    ) -> LLMResponse:

        latency = time.perf_counter() - start_time

        output_tokens = response.eval_count or 0

        speed = 0.0

        if response.eval_duration and output_tokens:

            speed = output_tokens / (
                response.eval_duration / 1e9
            )

        return LLMResponse(
            content=response.message.content or "",
            model=response.model or self.config.model,
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=output_tokens,
            latency=latency,
            tokens_per_second=speed
        )


    # ------------------------------------
    # Synchronous chat
    # ------------------------------------

    @retry_policy
    def chat(self, messages: list[dict]) -> LLMResponse:

        start_time = time.perf_counter()

        response = self.client.chat(
            model=self.config.model,
            messages=messages,
            options=self._options()
        )

        return self._build_response(
            response,
            start_time
        )


    # ------------------------------------
    # Asynchronous chat
    # ------------------------------------

    @retry_policy
    async def async_chat(
        self,
        messages: list[dict]
    ) -> LLMResponse:

        start_time = time.perf_counter()

        response = await self.async_client.chat(
            model=self.config.model,
            messages=messages,
            options=self._options()
        )

        return self._build_response(
            response,
            start_time
        )


    # ------------------------------------
    # Structured outputs
    # ------------------------------------

    @retry_policy
    def structured_chat(
        self,
        messages: list[dict],
        schema: type[T]
    ) -> T:

        response = self.client.chat(
            model=self.config.model,
            messages=messages,
            format=schema.model_json_schema(),
            options={
                **self._options(),
                "temperature": 0
            }
        )

        return schema.model_validate_json(
            response.message.content or ""
        )


    # ------------------------------------
    # Streaming chat
    # ------------------------------------

    def stream_chat(
        self,
        messages: list[dict]
    ) -> Iterator[str]:

        stream = self.client.chat(
            model=self.config.model,
            messages=messages,
            options=self._options(),
            stream=True
        )

        for chunk in stream:

            content = chunk.message.content

            if content:
                yield content
