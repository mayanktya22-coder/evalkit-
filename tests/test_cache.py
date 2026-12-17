"""Tests for the disk cache."""

from pathlib import Path

from evalkit.clients.cache import DiskCache


def test_make_key_is_stable() -> None:
    """Same model, prompt, and params give the same key."""
    first = DiskCache.make_key("m1", "hello", {"temperature": 0.0, "max_tokens": 10})
    second = DiskCache.make_key("m1", "hello", {"max_tokens": 10, "temperature": 0.0})
    assert first == second


def test_make_key_changes_with_inputs() -> None:
    """A change in model, prompt, or params gives a new key."""
    base = DiskCache.make_key("m1", "hello", {"temperature": 0.0})
    assert base != DiskCache.make_key("m2", "hello", {"temperature": 0.0})
    assert base != DiskCache.make_key("m1", "bye", {"temperature": 0.0})
    assert base != DiskCache.make_key("m1", "hello", {"temperature": 0.7})


def test_set_and_get_roundtrip(tmp_path: Path) -> None:
    """A stored entry comes back unchanged."""
    cache = DiskCache(tmp_path)
    key = DiskCache.make_key("m1", "hello", {})
    payload = {"text": "hi", "model": "m1", "usage": {"total_tokens": 3}}

    cache.set(key, payload)

    assert cache.get(key) == payload
    assert (tmp_path / key[:2] / f"{key}.json").exists()


def test_get_missing_returns_none(tmp_path: Path) -> None:
    """A miss returns None."""
    cache = DiskCache(tmp_path)
    assert cache.get("a" * 64) is None


def test_get_corrupt_file_returns_none(tmp_path: Path) -> None:
    """A broken cache file counts as a miss."""
    cache = DiskCache(tmp_path)
    key = "b" * 64
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    assert cache.get(key) is None
