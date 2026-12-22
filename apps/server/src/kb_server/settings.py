from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The same values as the framework's huggingface Device. Defined here because importing
# that one loads torch, and every process reads Settings, not only the worker.
type Device = Literal["auto", "cuda", "mps", "cpu"]
type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

type Positive = Annotated[int, Field(gt=0)]

# A full commit hash: a branch or a tag moves, so a version's provenance would stop
# naming the model that made its vectors
type Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]

type NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Settings(BaseSettings):
    """Configuration from KB_* environment variables, or a .env file next to where it runs.

    Every process reads the same Settings. Worker-only fields have defaults, or are None
    until set, so the API server and create-admin start without them; the worker checks
    the ones it needs when it builds its tools.
    """

    # hide_input_in_errors: a whole-model error would print every input, and
    # KB_DATABASE_URL holds the password
    model_config = SettingsConfigDict(
        env_prefix="KB_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    # every process
    database_url: str  # holds the password: .env only, never committed
    log_level: LogLevel = "INFO"

    # the API: sessions and requests
    session_ttl_hours: Positive = 12
    act_for_headers: tuple[str, ...] = ("x-act-for-user",)
    max_upload_mb: Positive = 50

    # file storage: the API writes originals, the worker reads them, so both need the same
    storage_kind: Literal["local", "s3"] = "local"
    storage_path: Path

    # worker, preparation: candidate profiles, most specific first
    profiles: tuple[str, ...] = ("vn_regulation",)
    fallback_profile: str = "plain"
    # counted in words, so no model's tokenizer is needed; 450 words is about 512
    # bge-m3 tokens for Vietnamese (1.10 tokens per word)
    chunk_words: Positive = 450

    # worker and search, models: each a hub id and the commit it loads, from the
    # Hugging Face cache (offline only when HF_HUB_OFFLINE=1 is in the environment)
    embedder_model: str = "BAAI/bge-m3"
    embedder_revision: Revision = "5617a9f61b028005a4858fdac845db406aefb181"
    embedder_device: Device = "cpu"
    # memory and speed only; the vectors don't change
    embedder_batch_size: Positive = 32

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: Revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    # the most tokens read of each question-passage pair; the rest is cut. Below
    # bge-reranker-v2-m3's own 8192: each pair costs time in proportion to its length
    reranker_max_length: Positive = 1024
    reranker_device: Device = "auto"
    reranker_batch_size: Positive = 8
    rerank_depth: Positive = 30

    search_max_limit: Positive = 5

    # answers (POST /answer, /openai/v1): a local model behind an OpenAI-compatible
    # server, e.g. Ollama at http://localhost:11434/v1. Unset: answering is off
    chat_url: str | None = None
    chat_model: str | None = None
    # the whole generation waits on one read: a local model can take a minute
    chat_timeout_seconds: Annotated[float, Field(gt=0)] = 300.0
    chat_max_output_tokens: Positive = 1024
    # the passages an answer not from a named article is written from (at most
    # KB_RERANK_DEPTH)
    answer_passages: Positive = 5

    # worker, index
    # the organization whose documents these are, as askers name it: written before
    # each chunk's text for the models to read. Changing it needs kb-server reindex
    issuer: NonBlank | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "kb_chunks_v3"
    qdrant_api_key: SecretStr | None = None

    # worker, the job loop
    worker_poll_seconds: Annotated[float, Field(gt=0)] = 2.0
    job_max_attempts: Annotated[int, Field(ge=1)] = 3
    job_timeout_minutes: Positive = 60  # longer than the longest real job

    @model_validator(mode="after")
    def _check_rerank_depth_covers_search_max_limit(self) -> Self:
        """Refuse a search limit the reranker can't fill.

        Raises:
            ValueError: `search_max_limit` is above `rerank_depth`.
        """
        # Checked at load, not per request: a search would otherwise return fewer
        # passages than asked for, and the caller couldn't tell why
        if self.search_max_limit > self.rerank_depth:
            raise ValueError(
                f"KB_SEARCH_MAX_LIMIT ({self.search_max_limit}) is above "
                f"KB_RERANK_DEPTH ({self.rerank_depth}): search can't return more "
                "passages than it reranks. Lower the limit or raise the depth."
            )
        return self

    @model_validator(mode="after")
    def _check_rerank_depth_covers_answer_passages(self) -> Self:
        """Refuse answers written from more passages than the reranker reads.

        Raises:
            ValueError: `answer_passages` is above `rerank_depth`.
        """
        # The answers' ranked search is a statement of its own, limited to
        # KB_ANSWER_PASSAGES, so it's bounded by the depth, as search is
        if self.answer_passages > self.rerank_depth:
            raise ValueError(
                f"KB_ANSWER_PASSAGES ({self.answer_passages}) is above "
                f"KB_RERANK_DEPTH ({self.rerank_depth}): an answer can't be written "
                "from more passages than search reranks. Lower the count or raise "
                "the depth."
            )
        return self
