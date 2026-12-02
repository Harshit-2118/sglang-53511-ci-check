# PyTorch #207085: candidate fix and CPU validation

This is one candidate bug fix, not multiple upstream contributions. No upstream PyTorch PR has been opened.

Issue: https://github.com/pytorch/pytorch/issues/207085

## Problem and change

The exporter optimizes its ONNX graph before applying caller-supplied input and output names. Assigning a boundary name already used by a different value can create invalid SSA definitions, such as Identity(x) -> x.

The candidate preserves requested boundary names by assigning unused names to conflicting internal values. Initializer entries are detached and reinserted when their names change, including name permutations. Conflicting explicit input/output names on distinct values now raise ValueError instead of producing an invalid model. A shared input/output value can retain one name when no separate value is introduced.

The implementation changes torch/onnx/_internal/exporter/_ir_passes.py and _core.py. The patch also adds test/onnx/exporter/test_value_names.py.

## Evidence

Baseline run: https://github.com/Harshit-2118/sglang-53511-ci-check/actions/runs/46843641843

The baseline completed 14 cases: nine passed and five optimized identity-like cases failed ONNX SSA validation. Their non-optimized counterparts and detach/clone controls passed.

Initial candidate run: https://github.com/Harshit-2118/sglang-53511-ci-check/actions/runs/46844796912

All 11 test methods passed, including subcases.

Final regression run: https://github.com/Harshit-2118/sglang-53511-ci-check/actions/runs/46845554019

All 43 parametrized PyTorch regression tests passed. This run verified the original Python source blob hashes, checked that fix.patch applies cleanly, and confirmed the applied files match the tested candidate byte-for-byte. Tests cover ONNX full checking, CPU runtime/eager value comparisons, exact boundary names, optimization on/off, weight and intermediate collisions, permutations, duplicate/empty-name rejection, multiple dtypes, dynamic dimensions, metadata, and nested graph captures.

An intermediate expanded run stopped before tests because the runner lacked unittest-xml-reporting. That dependency was added before the final passing run.

## Environment and limits

Python 3.12.16; torch 2.17.0.dev20261201+cpu at 1776997c771aabca59d7fa645ff5bc134f7916ba; ONNX 1.23.2; ONNX Runtime 1.32.0; onnxscript 0.7.2; onnx_ir 1.1.0; NumPy 2.5.5.

The candidate Python modules were applied over a pinned CPU wheel. This is not a complete PyTorch source build. Full repository lint and minimum-dependency compatibility checks have not been run. No GPU, model weights, or paid compute were used.

## Review the patch

[fix.patch](fix.patch) contains the two implementation changes and the regression test file. Apply it from a matching PyTorch checkout with git apply. The validation workflow records the exact commands used.

## AI assistance

ChatGPT/Codex prepared this candidate and ran remote checks at the contributor's request. The contributor must review and understand the implementation before an upstream submission. PyTorch's disclosure and human-commentary requirements apply to any upstream PR.
