from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_env: str = "local"
    max_image_size_mb: int = 10
    log_file_path: str = "artifacts/service_requests.jsonl"
    use_mock_model: bool = False

    active_model_version: str = "v1_rtdetr_l_finetuned"
    model_path: str = "artifacts/published/rtdetr_l_finetuned.onnx"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
