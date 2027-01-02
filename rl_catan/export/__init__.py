"""Web FP16 binary exporter, zero-PyTorch NumPy verifier, and WebGPU ONNX exporter
for Isles of Casco (Catan 5e)."""

from .export_catan_web import (
    CATAN_COACH_MANIFEST_FILE,
    CATAN_COACH_WEIGHTS_FILE,
    CATAN_FLAGSHIP_ONNX_FILE,
    NumpyCatanCPUStudentInference,
    export_catan_cpu_student_web,
    export_catan_flagship_onnx,
    verify_catan_web_export,
)

__all__ = [
    "CATAN_COACH_MANIFEST_FILE",
    "CATAN_COACH_WEIGHTS_FILE",
    "CATAN_FLAGSHIP_ONNX_FILE",
    "NumpyCatanCPUStudentInference",
    "export_catan_cpu_student_web",
    "export_catan_flagship_onnx",
    "verify_catan_web_export",
]
