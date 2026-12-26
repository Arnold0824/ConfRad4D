"""Deployment helpers (lazy ONNX export import so optional onnx/onnxruntime dependencies stay optional)."""
from __future__ import annotations


def __getattr__(name: str):
    if name == "export_and_verify_onnx":
        from src.deploy.export_onnx import export_and_verify_onnx

        return export_and_verify_onnx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["export_and_verify_onnx"]
