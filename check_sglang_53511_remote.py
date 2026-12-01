"""Compare SGLang's CPU prefix-defer logic with PR #53511.

Run: python check_sglang_53511_remote.py /path/to/sglang cb4d34b b1a04ee
Requires Git and CPU PyTorch. The script runs the two scheduler methods against
the same SGLang RadixCache implementation. It does not start an inference server.
The checkout must contain both revisions, including PR ref refs/pull/53511/head.
"""

import argparse
import ast
import dataclasses
import logging
import math
import statistics
import subprocess
import sys
import time
from array import array
from collections import defaultdict
from enum import Enum
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import NamedTuple

import torch

SOURCE = "python/sglang/srt"
POLICY_FILE = "managers/schedule_policy.py"


def read_source(repo, rev, relative_path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{rev}:{SOURCE}/{relative_path}"], text=True
    )


def load_nodes(repo, rev, path, names, scope, class_name=None):
    parsed = ast.parse(read_source(repo, rev, path))
    module_nodes = parsed.body
    if class_name:
        module_nodes = next(
            node.body
            for node in module_nodes
            if getattr(node, "name", None) == class_name
        )
    named = {getattr(node, "name", None): node for node in module_nodes}
    future = ast.parse("from __future__ import annotations").body[0]
    tree = ast.Module(body=[future, *(named[name] for name in names)], type_ignores=[])
    exec(compile(tree, f"{rev}:{path}", "exec"), scope)  # noqa: S102


def load_comparison(repo, base, head):
    # The simulated cache runs without a GPU allocator, eviction, context
    # parallelism or event emission. The lookup and insert logic is upstream.
    module = ModuleType("sglang_cpu_prefix_check")
    sys.modules[module.__name__] = module
    scope = module.__dict__
    scope.update(
        torch=torch,
        dataclasses=dataclasses,
        array=array,
        defaultdict=defaultdict,
        math=math,
        sys=sys,
        time=time,
        logger=logging.getLogger(__name__),
        NamedTuple=NamedTuple,
        Enum=Enum,
        MappingProxyType=MappingProxyType,
        is_cp_sharded_padded=lambda: False,
        get_eviction_strategy=lambda *_: None,
    )
    cache_files = "mem_cache/"
    schema = cache_files + "base_prefix_cache.py"
    base_methods = [
        "root_node_handle",
        "staged_storage_prefix_end",
        "window_reprefill_tail_tokens",
    ]
    load_nodes(repo, base, schema, base_methods, scope, "BasePrefixCache")
    scope["BasePrefixCache"] = type(
        "SimulatedPrefixCache", (), {name: scope[name] for name in base_methods}
    )
    load_nodes(
        repo,
        base,
        schema,
        [
            "MatchPrefixParams",
            "InsertParams",
            "InsertResult",
            "MatchResult",
            "zero_match_result",
        ],
        scope,
    )
    load_nodes(
        repo,
        base,
        cache_files + "events.py",
        ["LoRANameTable", "KvEventLoraNames", "KVCacheEventRecorder"],
        scope,
    )
    load_nodes(
        repo, base, cache_files + "cache_init_params.py", ["CacheInitParams"], scope
    )
    load_nodes(repo, base, cache_files + "utils.py", ["split_node_hash_value"], scope)
    load_nodes(
        repo,
        base,
        cache_files + "radix_cache.py",
        ["RadixKey", "TreeNode", "RadixCache"],
        scope,
    )
    load_nodes(
        repo,
        base,
        cache_files + "common.py",
        ["_req_radix_key", "match_kv_cache"],
        scope,
    )
    load_nodes(repo, base, POLICY_FILE, ["CacheAwarePolicy"], scope)
    load_nodes(
        repo,
        base,
        POLICY_FILE,
        [
            "_compute_prefix_matches",
            "_shortest_prefill_work",
            "_uniboost_phi",
            "_uniboost_current_gamma",
        ],
        scope,
        "SchedulePolicy",
    )
    baseline = scope["_compute_prefix_matches"]
    load_nodes(
        repo, head, POLICY_FILE, ["_compute_prefix_matches"], scope, "SchedulePolicy"
    )
    candidate = scope["_compute_prefix_matches"]
    scope["IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD"] = 32
    return scope, baseline, candidate


def make_requests(count, profile):
    lengths = [48, 12, 64, 96] if profile == "mixed" else [64]
    for index in range(count):
        group = index if profile == "cold-unique" else index % 8
        length = lengths[index % len(lengths)] + index % 7
        ids = [group + 1] * min(length, 32) + [index + 100] * max(0, length - 32)
        origin_end = len(ids) - index % 3
        yield SimpleNamespace(
            rid=index,
            origin_input_ids=array("q", ids[:origin_end]),
            output_ids=array("q", ids[origin_end:]),
            extra_key=None,
            cache_salt=None,
            cache_request_handle=None,
            arrival_processed_tokens=index * 16,
            _compute_max_prefix_len=lambda length: max(0, length - 1),
        )


def make_scheduler(scope, warm):
    cache = scope["RadixCache"].create_simulated()
    if warm:
        # A 48-token hit crosses the 32-token cutoff for building temporary
        # prefix groups. The other prefixes remain cold.
        key = scope["RadixKey"](token_ids=array("q", [1] * 32 + [100] * 16))
        cache.insert(scope["InsertParams"](key=key, value=torch.arange(48)))
    bindings = {
        name: scope[name]
        for name in (
            "_shortest_prefill_work",
            "_uniboost_phi",
            "_uniboost_current_gamma",
        )
    }
    scheduler = type("SchedulerFixture", (), bindings)()
    scheduler.tree_cache = cache
    scheduler.waiting_queue_radix_tree = scope["RadixCache"].create_simulated()
    scheduler.uniboost_rank_invariant = True
    scheduler.uniboost_alpha_s_per_token = 0.00002
    scheduler.uniboost_gamma = 1.0
    scheduler.uniboost_gamma_ada = None
    return scheduler


def compare(scope, baseline, candidate):
    comparisons = 0
    for policy_name in ("LPM", "SHORTEST_PREFILL_FIRST", "UNIBOOST"):
        policy = scope["CacheAwarePolicy"][policy_name]
        for profile in ("cold-unique", "shared", "mixed"):
            for warm in (False, True):
                for threshold in (0, 16, 32, 64):
                    scope["IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD"] = threshold
                    for force_miss in (False, True):
                        scope["envs"] = SimpleNamespace(
                            SGLANG_RADIX_FORCE_MISS=SimpleNamespace(
                                get=lambda force_miss=force_miss: force_miss
                            )
                        )
                        old_reqs, new_reqs = (
                            list(make_requests(64, profile)) for _ in range(2)
                        )
                        old = baseline(make_scheduler(scope, warm), old_reqs, policy)
                        new = candidate(make_scheduler(scope, warm), new_reqs, policy)
                        case = (policy_name, profile, warm, threshold, force_miss)
                        assert old == new, (case, old, new)
                        assert [
                            (r.prefix_len, r.num_matched_prefix_tokens)
                            for r in old_reqs
                        ] == [
                            (r.prefix_len, r.num_matched_prefix_tokens)
                            for r in new_reqs
                        ], case
                        if (
                            profile == "shared"
                            and threshold == 32
                            and not (warm or force_miss)
                        ):
                            assert len(new) == 56, case
                        if (
                            profile == "shared"
                            and threshold == 32
                            and warm
                            and not force_miss
                        ):
                            assert new_reqs[0].prefix_len == 48 and 0 not in new, case
                        comparisons += 1
    print(
        f"{comparisons} workload comparisons matched deferred request IDs and KV prefix counters."
    )


def shared_prefix_requests(count=2):
    requests = list(make_requests(count, "shared"))
    for request in requests:
        request.origin_input_ids = array("q", [1] * 32 + [100 + request.rid] * 16)
        request.output_ids = array("q")
    return requests


def check_edge_cases(scope, baseline, candidate):
    scope["IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD"] = 32
    scope["envs"] = SimpleNamespace(
        SGLANG_RADIX_FORCE_MISS=SimpleNamespace(get=lambda: False)
    )
    policies = scope["CacheAwarePolicy"]
    for label, match in (("baseline", baseline), ("candidate", candidate)):
        scheduler = make_scheduler(scope, warm=False)
        requests = shared_prefix_requests(4)
        requests[1].cache_salt = ""
        requests[2].cache_salt = "different-salt"
        requests[3].extra_key = "different-adapter"
        assert match(scheduler, requests, policies.LPM) == {1}, (label, "namespaces")

        # The deferred request can become the leader on the next pass, and
        # reversing their queue order must reverse the LPM tie-break.
        assert match(scheduler, [requests[1]], policies.LPM) == set(), (label, "reset")
        assert match(scheduler, [requests[1], requests[0]], policies.LPM) == {0}, (
            label,
            "arrival order",
        )

        for cached_length, expected in ((32, {1}), (33, set())):
            scheduler = make_scheduler(scope, warm=False)
            requests = shared_prefix_requests()
            warm_key = scope["RadixKey"](
                token_ids=requests[0].origin_input_ids[:cached_length]
            )
            scheduler.tree_cache.insert(
                scope["InsertParams"](key=warm_key, value=torch.arange(cached_length))
            )
            actual = match(scheduler, requests, policies.LPM)
            assert [r.prefix_len for r in requests] == [cached_length, 32]
            assert actual == expected, (label, "cache cutoff", cached_length, actual)

        for policy in (policies.SHORTEST_PREFILL_FIRST, policies.UNIBOOST):
            scheduler = make_scheduler(scope, warm=False)
            short, long = shared_prefix_requests()
            long.origin_input_ids.extend([101] * 32)
            short.cache_request_handle = short.rid
            long.cache_request_handle = long.rid
            long.arrival_processed_tokens = short.arrival_processed_tokens

            assert match(scheduler, [short, long], policy) == {long.rid}, (
                label,
                policy,
                "before staged prefetch",
            )
            scheduler.tree_cache.staged_storage_prefix_end = {
                short.rid: 0,
                long.rid: 64,
            }.__getitem__
            assert match(scheduler, [short, long], policy) == {short.rid}, (
                label,
                policy,
                "after staged prefetch",
            )
            assert short.prefix_len == long.prefix_len == 0, (
                label,
                policy,
                "device cache",
            )
    print("9 explicit edge-case outcomes matched for each revision.")


def benchmark(scope, baseline, candidate):
    scope["IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD"] = 32
    scope["envs"] = SimpleNamespace(
        SGLANG_RADIX_FORCE_MISS=SimpleNamespace(get=lambda: False)
    )
    policy = scope["CacheAwarePolicy"].LPM
    for count, profile, warm in (
        (1, "cold-unique", False),
        (128, "cold-unique", False),
        (128, "shared", False),
        (128, "shared", True),
    ):
        timings = [[], []]
        fixtures = [
            (make_scheduler(scope, warm), list(make_requests(count, profile)))
            for _ in range(2)
        ]
        methods = (baseline, candidate)
        for trial in range(28):
            for index in (0, 1) if trial % 2 == 0 else (1, 0):
                scheduler, requests = fixtures[index]
                clock_start = time.perf_counter_ns()
                methods[index](scheduler, requests, policy)
                if trial >= 8:
                    timings[index].append((time.perf_counter_ns() - clock_start) / 1000)
        before, after = (statistics.median(samples) for samples in timings)
        print(
            f"{count:>3} requests | {profile:11} | warm={warm!s:5} | {before:8.1f} -> {after:8.1f} us"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scope, baseline, candidate = load_comparison(
        args.repo, args.baseline, args.candidate
    )
    compare(scope, baseline, candidate)
    check_edge_cases(scope, baseline, candidate)
    benchmark(scope, baseline, candidate)


if __name__ == "__main__":
    main()
