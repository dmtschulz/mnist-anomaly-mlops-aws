from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

SAMPLE_IMAGE = Path(__file__).resolve().parent.parent / "data" / "sample_mnist.png"


@pytest.fixture
def sample_image_bytes() -> bytes:
    return SAMPLE_IMAGE.read_bytes()


@pytest.fixture
def half_model_path(tmp_path: Path) -> Path:
    """A tiny ONNX model that returns its input multiplied by 0.5.

    Real models are not stored in the repository. Any graph that maps
    (N, 1, 28, 28) to the same shape is enough to test the service, which
    also shows that inference depends only on the graph, not on the
    autoencoder architecture. Input and output names differ from the real
    export on purpose.
    """
    shape = ["batch", 1, 28, 28]
    graph = helper.make_graph(
        nodes=[helper.make_node("Mul", ["input", "half"], ["output"])],
        name="half",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        initializer=[helper.make_tensor("half", TensorProto.FLOAT, [], [0.5])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    return path
