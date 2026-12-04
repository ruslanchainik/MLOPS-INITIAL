from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://mlops:mlops@localhost:5432/mlops"
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_model_name: str = "claim-veracity"
    mlflow_model_alias: str = "champion"
    rabbitmq_url: str = "amqp://guest:guest@127.0.0.1:5673/"
    queue_name: str = "inference_tasks"
    queue_max_length: int = Field(default=20, ge=0)
    prefetch_count: int = Field(default=1, ge=1)
    inference_delay_seconds: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    worker_metrics_file: str | None = None
    worker_ready_file: str | None = None
    agent_queue_name: str = "agent_tasks"
    agent_queue_max_length: int = Field(default=20, ge=1)
    llm_enabled: bool = False
    llm_mock_mode: bool = True
    llm_require_approval: bool = True
    llm_model: str = "bonsai2-27b"
    llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_max_concurrent_requests: int = Field(default=2, ge=1, le=2)
    llm_requests_per_minute: int = Field(default=20, ge=1, le=20)
    llm_tokens_per_minute: int = Field(default=100000, ge=1, le=100000)
    llm_request_timeout_seconds: float = Field(default=45, gt=0, le=120)
    llm_enable_thinking: bool = False
    search_enabled: bool = False
    search_mock_mode: bool = True
    search_max_results: int = Field(default=5, ge=1, le=10)
    wikipedia_max_chars: int = Field(default=10000, ge=1)
    webpage_max_bytes: int = Field(default=500000, ge=1024, le=2000000)
    s3_endpoint_url: str = "http://rustfs:9000"
    s3_access_key: SecretStr = SecretStr("")
    s3_secret_key: SecretStr = SecretStr("")
    image_bucket: str = "factcheck-images"
    image_max_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=10 * 1024 * 1024)
    image_max_pixels: int = Field(default=16000000, ge=1024, le=25000000)
    image_max_count: int = Field(default=3, ge=1, le=5)

    @property
    def search_mode(self) -> str:
        if self.search_mock_mode:
            return "mock"
        return "live" if self.search_enabled else "disabled"

    @property
    def bonsai_limits(self) -> dict[str, int]:
        return {
            "concurrent_requests": self.llm_max_concurrent_requests,
            "requests_per_minute": self.llm_requests_per_minute,
            "tokens_per_minute": self.llm_tokens_per_minute,
        }

    @model_validator(mode="after")
    def safe_live_settings(self):
        # Consent is granted for a single call or a single task, never globally.
        if not self.llm_require_approval:
            raise ValueError("LLM_REQUIRE_APPROVAL must remain true")
        if not self.llm_base_url.startswith("https://"):
            raise ValueError("LLM_BASE_URL must use HTTPS")
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
