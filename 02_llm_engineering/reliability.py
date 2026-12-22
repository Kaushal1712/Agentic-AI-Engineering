import ollama
import httpx
import logging

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
    before_sleep_log
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

MODEL = "qwen2.5:7b"

client = ollama.Client(
    host="http://localhost:11434",
    timeout=30.0
)

def is_retryable(error):

    if isinstance(
        error,
        (
            ConnectionError,
            httpx.TransportError
        )
    ):
        return True

    if isinstance(error, ollama.ResponseError):

        return error.status_code in {
            408, 429, 500, 502, 503, 504
        }

    return False


@retry(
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
)
def reliable_chat(query):

    logger.info("Sending LLM request")

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": query
            }
        ],
        options={
            "temperature": 0.2
        }
    )

    return response.message.content


if __name__ == "__main__":

    try:

        result = reliable_chat(
            "Explain exponential backoff in two sentences."
        )

        print("\nResponse:")
        print(result)

    except Exception as error:

        logger.error(
            "Request failed: %s",
            error
        )