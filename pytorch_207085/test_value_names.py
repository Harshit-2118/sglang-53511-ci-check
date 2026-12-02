# Owner(s): ["module: onnx"]
"""Regression coverage for ONNX graph value naming."""

import json
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.onnx._internal.exporter import _ir_passes
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification


class Unary(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class Weighted(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([2., 3., 4., 5.]))
        self.w_1 = torch.nn.Parameter(torch.tensor([6., 7., 8., 9.]))

    def forward(self, x):
        return x * self.w + self.w_1


class Binary(torch.nn.Module):
    def forward(self, x, y):
        return x + y, x - y


def check_export(model, args, optimize=True, **kwargs):
    program = torch.onnx.export(
        model.eval(), args, dynamo=True, opset_version=18,
        optimize=optimize, verbose=False, **kwargs
    )
    proto = program.model_proto
    onnx.checker.check_model(proto, full_check=True)
    if kwargs.get("input_names"):
        names = [v.name for v in proto.graph.input]
        if names != kwargs["input_names"]:
            raise AssertionError(f"Input names changed: {names}")
    if kwargs.get("output_names"):
        names = [v.name for v in proto.graph.output]
        if names != kwargs["output_names"]:
            raise AssertionError(f"Output names changed: {names}")
    session = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {v.name: a.detach().numpy() for v, a in zip(proto.graph.input, args)}
    actual = session.run(None, feeds)
    with torch.no_grad():
        expected = model(*args)
    if not isinstance(expected, (tuple, list)):
        expected = (expected,)
    if len(actual) != len(expected):
        raise AssertionError("Output count changed")
    for a, e in zip(actual, expected):
        e = e.detach().numpy()
        if a.shape != e.shape or a.dtype != e.dtype:
            raise AssertionError(f"Shape/dtype changed: {a.shape}, {a.dtype} vs {e.shape}, {e.dtype}")
        np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-6)
    return program


@common_utils.instantiate_parametrized_tests
class ExportTests(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC
    @common_utils.parametrize("optimize", [False, True])
    @common_utils.parametrize(
        "operation", ["identity", "contiguous", "conj", "positive", "dropout", "detach", "clone"]
    )
    def test_original_matrix(self, operation, optimize):
        cases = {
            "identity": lambda x: x,
            "contiguous": lambda x: x.contiguous(),
            "conj": lambda x: torch.conj(x),
            "positive": lambda x: torch.positive(x),
            "dropout": lambda x: F.dropout(x, training=False),
            "detach": lambda x: x.detach(),
            "clone": lambda x: x.clone(),
        }
        check_export(Unary(cases[operation]), (torch.arange(4.),), optimize, input_names=["x"])

    @common_utils.parametrize("optimize", [False, True])
    @common_utils.parametrize(
        "case", ["input_weight", "output_weight", "both", "input_intermediate", "output_intermediate"]
    )
    def test_weight_and_intermediate_collisions(self, case, optimize):
        names = {
            "input_weight": {"input_names": ["w"]},
            "output_weight": {"output_names": ["w"]},
            "both": {"input_names": ["w"], "output_names": ["y"]},
            "input_intermediate": {"input_names": ["add"]},
            "output_intermediate": {"output_names": ["add"]},
        }[case]
        model = Unary(lambda x: (x + 1) * 2) if case == "output_intermediate" else Weighted()
        check_export(model, (torch.arange(4.),), optimize, **names)

    @common_utils.parametrize("optimize", [False, True])
    @common_utils.parametrize("boundary", ["inputs", "outputs"])
    def test_name_permutations(self, optimize, boundary):
        args = (torch.arange(4.), torch.arange(4.) * 3)
        names = {"input_names": ["y", "x"]} if boundary == "inputs" else {"output_names": ["sub", "add"]}
        check_export(Binary(), args, optimize, **names)

    @common_utils.parametrize("dtype", [torch.float64, torch.int32, torch.int64])
    def test_dtypes(self, dtype):
        check_export(Unary(lambda x: x), (torch.arange(4, dtype=dtype),), input_names=["x"])

    @common_utils.parametrize("optimize", [False, True])
    def test_distinct_explicit_boundary_name_conflict(self, optimize):
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            check_export(Unary(lambda x: x + 1), (torch.arange(4.),),
                         optimize, input_names=["x"], output_names=["x"])

    def test_shared_boundary_value_is_allowed(self):
        check_export(Unary(lambda x: x), (torch.arange(4.),), False,
                     input_names=["x"], output_names=["x"])

    @common_utils.parametrize("boundary", ["input_names", "output_names"])
    def test_duplicate_names_still_rejected(self, boundary):
        args = (torch.arange(4.), torch.arange(4.) * 3)
        message = "Input names cannot be duplicated" if boundary == "input_names" else "Output names cannot be duplicated"
        with self.assertRaisesRegex(ValueError, message):
            check_export(Binary(), args, **{boundary: ["same", "same"]})

    @common_utils.parametrize("boundary", ["input_names", "output_names"])
    def test_empty_names_rejected(self, boundary):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            check_export(Unary(lambda x: x + 1), (torch.arange(4.),), **{boundary: [""]})

    @common_utils.parametrize("batch", [2, 7])
    def test_dynamic_identity(self, batch):
        model = Unary(lambda x: x)
        program = torch.onnx.export(
            model, (torch.arange(12.).reshape(3, 4),), dynamo=True,
            input_names=["x"], opset_version=18, verbose=False,
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=16)}},
        )
        proto = program.model_proto
        onnx.checker.check_model(proto, full_check=True)
        session = ort.InferenceSession(proto.SerializeToString(),
                                       providers=["CPUExecutionProvider"])
        x = np.arange(batch * 4, dtype=np.float32).reshape(batch, 4)
        np.testing.assert_array_equal(session.run(None, {"x": x})[0], x)


@common_utils.instantiate_parametrized_tests
class IRTests(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC
    def test_initializer_permutation_and_metadata(self):
        a = ir.Value(name="a", const_value=ir.tensor(np.array([1.], dtype=np.float32)))
        b = ir.Value(name="b", const_value=ir.tensor(np.array([2.], dtype=np.float32)))
        model = ir.Model(ir.Graph([], [a, b], nodes=[], initializers=[a, b]), ir_version=10)
        _ir_passes.rename_outputs(model, ["b", "a"])
        self.assertIs(model.graph.initializers["b"], a)
        self.assertIs(model.graph.initializers["a"], b)
        self.assertEqual(a.metadata_props["pkg.torch.onnx.original_node_name"], "a")
        self.assertEqual(b.metadata_props["pkg.torch.onnx.original_node_name"], "b")

    @common_utils.parametrize("condition", [True, False])
    def test_nested_graph_capture(self, condition):
        h = onnx.helper
        t = onnx.TensorProto
        branch = lambda name: h.make_graph(
            [h.make_node("Identity", ["old"], ["requested"])],
            name, [], [h.make_tensor_value_info("requested", t.FLOAT, [4])]
        )
        graph = h.make_graph(
            [h.make_node("If", ["cond"], ["result"],
                         then_branch=branch("then"), else_branch=branch("else"))],
            "main",
            [h.make_tensor_value_info("old", t.FLOAT, [4]),
             h.make_tensor_value_info("cond", t.BOOL, [])],
            [h.make_tensor_value_info("result", t.FLOAT, [4])]
        )
        proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)])
        proto.ir_version = 10
        model = ir.from_proto(proto)
        _ir_passes.rename_inputs(model, ["requested", "cond"])
        renamed = ir.to_proto(model)
        onnx.checker.check_model(renamed, full_check=True)
        session = ort.InferenceSession(renamed.SerializeToString(),
                                       providers=["CPUExecutionProvider"])
        x = np.arange(4, dtype=np.float32)
        actual = session.run(None, {"requested": x, "cond": np.array(condition)})[0]
        np.testing.assert_array_equal(actual, x)


if __name__ == "__main__":
    print("VERSIONS", json.dumps({
        "torch": torch.__version__, "commit": torch.version.git_version,
        "onnx": onnx.__version__, "onnx_ir": ir.__version__, "ort": ort.__version__,
    }), flush=True)
    common_utils.run_tests()
