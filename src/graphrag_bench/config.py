from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    qdrant_url: str | None = None
    mlflow_experiment_name: str = "multihoprag-graphrag"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    spacy_model: str = "en_core_web_sm"
    device: str = "cuda"
    embed_batch_size: int = 64
    rerank_batch_size: int = 32
    random_seed: int = 42

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def kg_dir(self) -> Path:
        return self.data_dir / "kg"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant_db"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def mlflow_tracking_uri(self) -> str:
        db_path = (self.project_root / "mlflow.db").as_posix()
        return f"sqlite:///{db_path}"


def ensure_dirs(settings: Settings) -> None:
    for path in (
        settings.data_dir,
        settings.raw_dir,
        settings.kg_dir,
        settings.embeddings_dir,
        settings.qdrant_path,
        settings.artifacts_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
