"""Tests for production memory and initialization optimizations.

These tests use in-process fakes for torch/sentence-transformers so they do not
download models or require a GPU. The ChromaDB test only writes to tmp_path.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.config import Settings
from app.main import create_app
from app.services import embedding_service as embedding_module
from app.services import vector_store as vector_store_module
from app.services.embedding_service import (
    EmbeddingInputError,
    EmbeddingService,
    clear_embedding_service_cache,
    get_embedding_service,
)
from app.services.vector_store import (
    VectorStoreService,
    clear_chroma_system_cache,
    clear_vector_store_service_cache,
    get_vector_store_service_from_settings,
)

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_OFFLINE_ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _fake_torch(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda value: calls.append(("num", value))  # type: ignore[attr-defined]
    fake_torch.set_num_interop_threads = lambda value: calls.append(("interop", value))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return calls


def _fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    created: list[dict] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, *, device, local_files_only):
            self.model_name = model_name
            self.device = device
            self.local_files_only = local_files_only
            self.eval_called = False
            self.calls: list[dict] = []
            created.append(
                {
                    "model_name": model_name,
                    "device": device,
                    "local_files_only": local_files_only,
                    "instance": self,
                }
            )

        def get_embedding_dimension(self) -> int:
            return 4

        def eval(self) -> "FakeSentenceTransformer":
            self.eval_called = True
            return self

        def encode(
            self,
            sentences,
            *,
            batch_size: int = 32,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> np.ndarray:
            batch = list(sentences)
            self.calls.append(
                {
                    "batch": batch,
                    "batch_size": batch_size,
                    "convert_to_numpy": convert_to_numpy,
                    "normalize_embeddings": normalize_embeddings,
                    "show_progress_bar": show_progress_bar,
                }
            )
            vectors = np.zeros((len(batch), 4), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return created


def test_runtime_configuration_limits_threads_and_enables_offline_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (*_THREAD_ENV_VARS, *_OFFLINE_ENV_VARS, "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    torch_calls = _fake_torch(monkeypatch)

    embedding_module._configure_model_runtime(2, local_files_only=True)

    # Explicit operator overrides are respected; unset defaults are filled in.
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "2"
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "2"
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert torch_calls == [("num", 2), ("interop", 2)]


def test_model_loads_once_lazily_preload_and_inference_reuse_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (*_THREAD_ENV_VARS, *_OFFLINE_ENV_VARS, "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(name, raising=False)
    _fake_torch(monkeypatch)
    created = _fake_sentence_transformers(monkeypatch)

    service = EmbeddingService(
        model_name="fake-local-model",
        device="cpu",
        batch_size=8,
        expected_dimension=4,
        local_files_only=True,
        cpu_threads=2,
    )
    assert service.is_loaded is False
    assert service.load_count == 0
    assert created == []

    service.preload()
    assert service.is_loaded is True
    assert service.load_count == 1
    assert len(created) == 1
    model = created[0]["instance"]
    assert created[0]["model_name"] == "fake-local-model"
    assert created[0]["device"] == "cpu"
    assert created[0]["local_files_only"] is True
    assert model.eval_called is True

    first = service.embed_query("first query")
    second = service.embed_query("second query")
    batch = service.embed_texts(["alpha", "beta"])
    assert first.shape == (4,)
    assert second.shape == (4,)
    assert batch.shape == (2, 4)
    assert len(created) == 1
    assert service.load_count == 1
    assert [call["batch_size"] for call in model.calls] == [1, 1, 2]
    assert all(call["show_progress_bar"] is False for call in model.calls)

    # Calling preload again and resolving from the same settings returns the
    # same service/model instance (no duplicate model construction).
    assert service.preload() is service
    assert len(created) == 1


def test_embedding_service_rejects_invalid_cpu_threads() -> None:
    for invalid in (0, -1, True, "1"):
        with pytest.raises(EmbeddingInputError, match="cpu_threads"):
            EmbeddingService(cpu_threads=invalid)  # type: ignore[arg-type]


def test_embedding_singleton_is_thread_safe_and_keys_on_cpu_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict] = []

    class SlowSpyService:
        def __init__(self, **kwargs) -> None:
            time.sleep(0.02)
            created.append(kwargs)

    monkeypatch.setattr(embedding_module, "EmbeddingService", SlowSpyService)
    clear_embedding_service_cache()
    try:
        results: list[object] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def worker() -> None:
            try:
                barrier.wait(timeout=5)
                results.append(
                    get_embedding_service(
                        model_name="model-a",
                        device="cpu",
                        batch_size=4,
                        expected_dimension=8,
                        cpu_threads=1,
                    )
                )
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert not errors
        assert len(created) == 1
        assert len(results) == 8
        assert len({id(item) for item in results}) == 1
        assert created[0]["cpu_threads"] == 1

        other = get_embedding_service(
            model_name="model-a",
            device="cpu",
            batch_size=4,
            expected_dimension=8,
            cpu_threads=2,
        )
        assert other is not results[0]
        assert len(created) == 2
    finally:
        clear_embedding_service_cache()


def test_concurrent_embedding_requests_share_one_singleton_and_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict] = []

    class SlowModel:
        def __init__(self, model_name, *, device, local_files_only):
            time.sleep(0.03)
            self.device = device
            self.local_files_only = local_files_only
            self.calls: list[list[str]] = []
            created.append({"model_name": model_name, "instance": self})

        def get_embedding_dimension(self) -> int:
            return 4

        def eval(self) -> "SlowModel":
            return self

        def encode(
            self,
            sentences,
            *,
            batch_size: int = 32,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> np.ndarray:
            batch = list(sentences)
            self.calls.append(batch)
            time.sleep(0.01)
            vectors = np.zeros((len(batch), 4), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = SlowModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    _fake_torch(monkeypatch)
    clear_embedding_service_cache()
    try:
        worker_count = 6
        barrier = threading.Barrier(worker_count)
        services: list[object] = []
        outputs: list[np.ndarray] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker(index: int) -> None:
            try:
                barrier.wait(timeout=5)
                service = get_embedding_service(
                    model_name="fake-concurrent-model",
                    device="cpu",
                    batch_size=4,
                    expected_dimension=4,
                    local_files_only=True,
                    cpu_threads=1,
                )
                vector = service.embed_query(f"concurrent query {index}")
                with lock:
                    services.append(service)
                    outputs.append(vector)
            except BaseException as exc:  # pragma: no cover - failure path
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(index,))
            for index in range(worker_count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert not errors
        assert len(created) == 1
        assert len(services) == worker_count
        assert len({id(service) for service in services}) == 1
        assert services[0].load_count == 1  # type: ignore[attr-defined]
        assert len(outputs) == worker_count
        for vector in outputs:
            assert vector.shape == (4,)
            assert np.all(np.isfinite(vector))
            assert np.allclose(np.linalg.norm(vector), 1.0, atol=1e-5)
        assert len(created[0]["instance"].calls) == worker_count
    finally:
        clear_embedding_service_cache()


def _seed_mini_collection(db_dir: Path, collection_name: str) -> None:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(db_dir),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
    )
    collection = client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "fake-model",
            "embedding_dimension": 4,
        },
    )
    collection.add(
        ids=["chunk-a"],
        embeddings=[[1.0, 0.0, 0.0, 0.0]],
        documents=["Policy text for chunk A."],
        metadatas=[
            {
                "chunk_id": "chunk-a",
                "source": "sample.pdf",
                "page_number": 1,
                "content_type": "narrative",
            }
        ],
    )


def test_vector_store_client_and_query_collection_are_reused(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_memory_test"
    collection_name = "memory_test_chunks"
    _seed_mini_collection(db_dir, collection_name)
    settings = Settings(
        environment="test",
        chroma_db_dir=db_dir,
        chroma_collection_name=collection_name,
        embedding_dimension=4,
        embedding_model="fake-model",
    )
    clear_vector_store_service_cache()
    try:
        first = get_vector_store_service_from_settings(settings)
        second = VectorStoreService.from_settings(settings)
        assert first is second

        # Warm-up opens and validates the existing collection without writing.
        assert first.warm_up() is True

        lookup_calls = 0
        original_lookup = first._list_collection_names

        def counting_lookup(client):
            nonlocal lookup_calls
            lookup_calls += 1
            return original_lookup(client)

        first._list_collection_names = counting_lookup  # type: ignore[method-assign]
        cached_collection = first._query_collection
        first_matches = first.query_similarity([1.0, 0.0, 0.0, 0.0], n_results=1)
        calls_after_first = lookup_calls
        second_matches = first.query_similarity([1.0, 0.0, 0.0, 0.0], n_results=1)

        assert [match.chunk_id for match in first_matches] == ["chunk-a"]
        assert [match.chunk_id for match in second_matches] == ["chunk-a"]
        assert lookup_calls == calls_after_first
        assert first._query_collection is cached_collection

        other_settings = Settings(
            environment="test",
            chroma_db_dir=db_dir,
            chroma_collection_name="other_test_chunks",
            embedding_dimension=4,
            embedding_model="fake-model",
        )
        assert get_vector_store_service_from_settings(other_settings) is not first
    finally:
        clear_chroma_system_cache()
        clear_vector_store_service_cache()


def test_warm_up_does_not_create_a_missing_database(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing_chroma"
    store = VectorStoreService(
        db_dir=missing_dir,
        collection_name="missing_test_chunks",
        embedding_dimension=4,
        embedding_model="fake-model",
    )

    assert store.warm_up() is False
    assert not missing_dir.exists()


def _stub_preload_dependencies(
    monkeypatch: pytest.MonkeyPatch, calls: list[str], *, fail_embedding: bool = False
) -> None:
    class ReadyEmbedding:
        dimension = 384

        def preload(self):
            calls.append("embedding")
            if fail_embedding:
                raise RuntimeError("model missing")
            return self

    class ReadyStore:
        def warm_up(self) -> bool:
            calls.append("store")
            return True

    monkeypatch.setattr(
        embedding_module,
        "get_embedding_service_from_settings",
        lambda settings: ReadyEmbedding(),
    )
    monkeypatch.setattr(
        vector_store_module,
        "get_vector_store_service_from_settings",
        lambda settings: ReadyStore(),
    )


def test_preload_runtime_warms_embedding_and_store(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _stub_preload_dependencies(monkeypatch, calls)

    main_module._preload_runtime(Settings(environment="test"))

    assert calls == ["embedding", "store"]


def test_preload_runtime_logs_failure_without_crashing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[str] = []
    _stub_preload_dependencies(monkeypatch, calls, fail_embedding=True)

    with caplog.at_level("ERROR"):
        main_module._preload_runtime(Settings(environment="test"))

    assert calls == ["embedding", "store"]
    assert "Embedding model preload failed" in caplog.text


def test_lifespan_only_preloads_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _stub_preload_dependencies(monkeypatch, calls)

    disabled_app = create_app(Settings(environment="test", embedding_preload=False))
    with TestClient(disabled_app):
        pass
    assert calls == []

    enabled_app = create_app(Settings(environment="test", embedding_preload=True))
    with TestClient(enabled_app):
        pass
    assert calls == ["embedding", "store"]
