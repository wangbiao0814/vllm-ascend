# SPDX-License-Identifier: Apache-2.0
"""Compare LRU and RPLRU using the A2/A3 HiSparse resolver in this checkout.

Examples (run from the compiled checkout):
  python3 benchmarks/compare_hisparse_pr.py --execution cpu --scenario zipf
  python3 benchmarks/compare_hisparse_pr.py --mtp 3 --requests 1 8 32 --measure all
  python3 benchmarks/compare_hisparse_pr.py --scenario hit-rate-sweep --hit-rates 0 50 90 100

All traces bypass Resident. Each request replays the same sequence in its own cache.
Timings are median microseconds per batch step. Gather replays saved swap plans.
Combined times the resolver and compact gather together, excluding attention.
"""

import argparse
import ctypes
import os
import random
import sys
from contextlib import contextmanager
from copy import copy
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

MEASURES = ("resolver", "gather", "combined")
SCENARIOS = (
    "hit-rate-sweep",
    "reuse-plus-scan",
    "sliding-window",
    "sliding-random",
    "cyclic-overflow",
    "disjoint",
    "zipf",
)


def zipf_trace(args):
    """Sample each query without replacement from a fixed Zipf popularity ranking."""
    rng = np.random.default_rng(args.zipf_seed)
    log_weights = -args.zipf_alpha * np.log(np.arange(1, args.zipf_size + 1))
    for _ in range(args.zipf_warmup + args.rounds):
        tokens = []
        for _ in range(args.mtp + 1):
            # Gumbel top-k samples distinct IDs within a query. Independent
            # queries may overlap, leaving MTP deduplication to the resolver.
            scores = log_weights + rng.gumbel(size=args.zipf_size)
            ids = np.argpartition(scores, -args.topk)[-args.topk :]
            tokens.extend(ids[np.argsort(-scores[ids])].tolist())
        yield tokens


def make_trace(args, name, pct):
    k, q, hot = args.topk, args.mtp + 1, args.hot_size
    width = k * q
    if name == "zipf":
        yield from zipf_trace(args)
        return
    if name == "hit-rate-sweep":
        # Keep measured token IDs identical with and without full prefill.
        distinct = args.distinct or width
        hits = round(distinct * pct / 100)
        if args.prefill_hot:
            filler = distinct + args.rounds * (distinct - hits)
            for start in range(0, hot - distinct, width):
                count = min(width, hot - distinct - start)
                yield [filler + start + i % count for i in range(width)]
        yield [i % distinct for i in range(width)]
        for step in range(args.rounds):
            fresh = distinct + step * (distinct - hits)
            tokens = [
                i * hits // distinct
                if (i + 1) * hits // distinct != i * hits // distinct
                else fresh + i - i * hits // distinct
                for i in range(distinct)
            ]
            yield [tokens[i % distinct] for i in range(width)]
        return
    if name == "sliding-random":
        # Same per-round overlap and MTP duplicate positions as sliding-window.
        # Randomize which slots survive so uniform tiles are not guaranteed.
        rng = random.Random(42)
        size, advance = k + (q - 1) * (k // 2), k // 4
        window = list(range(size))
        for step in range(args.rounds):
            if step:
                start = size + (step - 1) * advance
                window = rng.sample(window, size - advance) + list(range(start, start + advance))
            rng.shuffle(window)
            yield [window[row * (k // 2) + col] for row in range(q) for col in range(k)]
        return
    # Match the original ablation scenarios, including cold start and MTP overlap.
    for step in range(args.rounds):
        if name == "sliding-window":
            start = step * (k // 4)
            yield [start + row * (k // 2) + col for row in range(q) for col in range(k)]
        elif name == "reuse-plus-scan" and step % 4 < 2:
            yield [(row * (k // 2) + col) % (2 * k) for row in range(q) for col in range(k)]
        elif name == "cyclic-overflow":
            yield [(step * width + pos) % (hot + k) for pos in range(width)]
        else:
            start = 2 * k + step * width
            yield list(range(start, start + width))


def benchmark_cases(args):
    """Keep the same source table and trajectory across independently timed phases."""
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    if args.split_phases and args.scenario == "all":
        names = ("sliding-window", "sliding-random")
    for name in names:
        for pct in args.hit_rates if name == "hit-rate-sweep" else [None]:
            trace = list(make_trace(args, name, pct))
            source_tokens = args.zipf_size if name == "zipf" else max(map(max, trace)) + 1
            if not args.split_phases:
                # Reserve the same source table as the fully primed fixed-hit sweep.
                if pct is not None and not args.prefill_hot:
                    source_tokens += args.hot_size - (args.distinct or (args.mtp + 1) * args.topk)
                if pct is not None and args.fixed_source:
                    # Keep the zero-hit page-table geometry even when fewer fresh IDs are needed.
                    source_tokens = args.hot_size + args.rounds * (args.distinct or (args.mtp + 1) * args.topk)
                yield name if pct is None else f"target-{pct}%", pct, trace, len(trace) - args.rounds, source_tokens
                continue
            # Both sliding generators retain the previous window except for
            # topk / 4 fresh tokens. Include the last partial refill in cold.
            first = len(set(trace[0]))
            step = args.topk // 4
            full = 1 + (args.hot_size - first + step - 1) // step
            if full >= len(trace):
                raise ValueError(f"--split-phases requires at least {full + 1} rounds for this Hot size")
            for phase, start, stop in (("cold", 0, full), ("mixed", 1, full), ("steady", full, len(trace))):
                if start < stop:
                    yield f"{name}/{phase}", None, trace[:stop], start, source_tokens


def reference(trace, capacity, probation):
    """Per-request CPU reference. Queue stores logical IDs in eviction order."""
    queue, ages, result = [], {}, []
    for seq in trace:
        want = dict.fromkeys(seq)
        hits = [x for x in queue if x in want]
        refill = [x for x in want if x not in ages]
        survivors = [x for x in queue if x not in want]
        survivors = survivors[max(0, len(queue) + len(refill) - capacity) :]
        if probation is None:
            queue = survivors + refill + hits
            ages = dict.fromkeys(queue, 0)
        else:
            ages = {x: min(32767, ages[x] + 1) for x in survivors}
            older = [x for x in survivors if ages[x] >= probation]
            younger = [x for x in survivors if ages[x] < probation]
            queue = older + refill + younger + hits
            ages.update(dict.fromkeys(refill, probation))
            ages.update(dict.fromkeys(hits, 0))
        result.append((len(want), len(refill)))
    return result


def check_op_api(vendor):
    """Check the generated interface before calling the untyped ACLNN function pointer."""
    library = vendor / "op_api/lib/libcust_opapi.so"
    try:
        api = ctypes.CDLL(str(library), mode=os.RTLD_LAZY)
        for name in ("aclnnHisparseResolveResidencyGetWorkspaceSize", "aclnnHisparseResolveResidency"):
            getattr(api, name)
    except (OSError, AttributeError) as exc:
        raise SystemExit(
            f"Cannot load HiSparse from {library}: {exc}. Rebuild the custom operators from this branch."
        ) from exc
    print(f"op_api={library.resolve()}", flush=True)
    headers = list((vendor / "op_api/include").rglob("aclnn_hisparse_resolve_residency.h"))
    if not headers:
        print("No installed resolver header. ACLNN signature could not be verified.", flush=True)
    for header in headers:
        declaration = header.read_text().rpartition("aclnnHisparseResolveResidencyGetWorkspaceSize")[2]
        params = declaration.partition("(")[2].partition(")")[0].split(",")
        # 7 inputs, 16 attributes, 14 outputs, workspace size and executor.
        if len(params) != 39 or "probationage" not in params[22].lower().replace("_", ""):
            raise SystemExit(
                f"Incompatible ACLNN header {header}: expected 39 arguments with probationAge at position 23. "
                "Rebuild both the custom operators and the torch extension from this branch."
            )
        print(f"op_api_header={header} (39 arguments)", flush=True)


def load_npu(args):
    root = Path.cwd()
    pkg = root / "vllm_ascend"
    if not (pkg / "hisparse/cache_ops.py").is_file():
        raise SystemExit("Run from the root of the compiled vllm-ascend checkout.")
    vendor = pkg / "_cann_ops_custom/vendors/custom_transformer"
    lib = vendor / "op_api/lib"
    if not lib.is_dir():
        raise SystemExit(
            f"Missing {lib}. Rebuild with COMPILE_CUSTOM_KERNELS=1 and lowercase SOC_VERSION "
            "(e.g. ascend910_9382 on the corresponding A3)."
        )
    # Let the dynamic loader see this checkout before the first torch import.
    env = os.environ.copy()
    for key, path in (("ASCEND_CUSTOM_OPP_PATH", vendor), ("LD_LIBRARY_PATH", lib)):
        entries = [x for x in env.get(key, "").split(":") if x and x != str(path)]
        env[key] = ":".join([str(path)] + entries)
    if env != dict(os.environ):
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    sys.path.insert(0, str(root))
    import torch
    import torch_npu

    from vllm_ascend import vllm_ascend_C as ext

    if Path(ext.__file__).resolve().parent != pkg.resolve():
        raise SystemExit(f"Wrong extension: {ext.__file__}")
    torch.npu.set_device(0)
    ns = torch.ops._C_ascend
    if not hasattr(ns, "hisparse_resolve_residency") or not hasattr(ns, "hisparse_resolver_validate_scratch"):
        raise SystemExit("Missing HiSparse operators. Rebuild the torch extension from this branch.")
    schema = ns.hisparse_resolve_residency.default._schema
    names = [arg.name for arg in schema.arguments]
    if len(names) != 30 or names[-3:] != ["ages", "probation_age", "pending_age"]:
        raise SystemExit(f"Unexpected resolver schema. Rebuild this branch's torch extension. {schema}")
    check_op_api(vendor)
    for with_age in (False, True):
        ns.hisparse_resolver_validate_scratch(args.hot_size, (args.mtp + 1) * args.topk, with_age)
    print(f"device={torch.npu.get_device_name(0)} torch={torch.__version__} torch_npu={torch_npu.__version__}")
    print(f"extension={ext.__file__}", flush=True)
    return torch


@contextmanager
def kv_payload(torch, args, nblocks, measure):
    """Share one mapped Host pool and one Hot buffer across serial trials."""
    if measure == "resolver":
        yield None, None
        return

    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    # Source and Hot block tables both start at physical block 1.
    host_rows = (1 + args.requests * nblocks) * 128
    hot_blocks = 1 + args.requests * (args.hot_size // 128)
    print(
        f"measure={measure} row_bytes={args.row_bytes} mapped_host_MiB={host_rows * args.row_bytes / 2**20:.1f} "
        f"hot_MiB={hot_blocks * 128 * args.row_bytes / 2**20:.1f}",
        flush=True,
    )
    host = allocate_mapped_host((host_rows, args.row_bytes), torch.uint8, memfabric=args.memfabric)
    mapping = host._hisparse_registration
    try:
        # Stamp every word with the physical Host row ID for validation against tags.
        host.view(torch.int32).copy_(torch.arange(host_rows, dtype=torch.int32)[:, None])
        hot = torch.empty((hot_blocks, 128, args.row_bytes), device="npu:0", dtype=torch.uint8)
        yield partial(HiSparseNPUOps(mapping).hisparse_gather_compact, host, hot), hot
    finally:
        # compare() drains the stream and destroys its graphs before returning.
        mapping.close()


class Runner:
    def __init__(self, torch, args, inputs, nblocks, expected, with_age, prime, measure, gather):
        self.torch, self.args, self.inputs, self.prime = torch, args, inputs, prime
        self.gather = gather
        self.gather_only = measure == "gather"
        self.plans = []
        self.name = "RPLRU" if with_age else "LRU"
        self.samples, self.graph = [], None
        self.expected = expected
        req, q, k, hot, block = args.requests, args.mtp + 1, args.topk, args.hot_size, 128
        rows, width = req * q, q * k
        device = "npu:0"

        def table(n):
            return torch.arange(1, 1 + n * req, dtype=torch.int32).view(req, n).to(device)

        source = table(nblocks)
        resident = torch.zeros_like(source)
        hot_table = table(hot // block)
        states = torch.arange(req, dtype=torch.int32)
        requests = states.repeat_interleave(q).to(device)
        valid = torch.tensor([rows], dtype=torch.int32, device=device)
        self.tags = torch.empty((req, hot), dtype=torch.int32, device=device)
        self.initial = torch.arange(hot, dtype=torch.int16).repeat(req, 1).to(device)
        self.lru = torch.empty_like(self.initial)
        age_args = ()
        self.with_age = with_age
        if with_age:
            # Each state owns a 32-byte suffix row and a 32-byte pending counter row.
            self.ages = torch.zeros((req, 16), dtype=torch.int16, device=device)
            self.pending = torch.zeros((req, 8), dtype=torch.int32, device=device)
            age_args = (self.ages, args.probation_age, self.pending)
        out, resolved, attention, sh, sd = (torch.empty_like(inputs[0]) for _ in range(5))
        counts, swaps = torch.empty_like(requests), torch.empty_like(requests)
        self.plan = (sh, sd, swaps)
        self.errors = torch.empty((len(inputs), rows, 8), dtype=torch.int32, device=device)
        self.op = torch.ops._C_ascend.hisparse_resolve_residency.default
        before = (hot_table, requests, states.to(device), source, resident, valid, self.tags, self.lru, out, resolved)
        after = (
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            None,
            (1 + req * nblocks) * block,
            block,
            block,
            block,
            0,
            block,
            width,
            block + hot * req,
            *age_args,
        )
        self.calls = [(x, *before, error, *after) for x, error in zip(inputs, self.errors.unbind(0))]
        self.measured = self.calls[prime:]

    def reset(self, *, prime=True):
        if self.gather_only and prime:
            for plan in self.plans[: self.prime]:
                self.gather(*plan)
            return
        self.errors.fill_(-1)
        self.tags.fill_(-1)
        self.lru.copy_(self.initial)
        if self.with_age:
            self.ages.zero_()
            self.pending.zero_()
        if prime:
            for i in range(self.prime):
                self.op(*self.calls[i])
                if self.gather is not None:
                    self.gather(*self.plan)

    def run(self):
        if self.gather_only:
            for plan in self.plans[self.prime :]:
                self.gather(*plan)
        elif self.gather is not None:
            for call in self.measured:
                self.op(*call)
                self.gather(*self.plan)
        else:
            for call in self.measured:
                self.op(*call)

    def build_plans(self):
        """Freeze each round before the resolver overwrites its compact outputs."""
        self.reset(prime=False)
        for call in self.calls:
            self.op(*call)
            self.plans.append(tuple(t.clone() for t in self.plan))
        self.check()
        counts = self.torch.stack([plan[2] for plan in self.plans]).cpu()
        totals = counts.view(len(self.calls), self.args.requests, -1).sum(dim=2)
        expected = [[misses] * self.args.requests for _, misses in self.expected]
        if (counts < 0).any() or (counts > self.args.topk).any() or totals.tolist() != expected:
            raise RuntimeError(f"{self.name} compact swap counts differ from the reference")

    def check_payload(self, hot):
        # The table is contiguous after the reserved null block. Check both
        # ends of every live row, including slots populated during priming.
        tags = self.tags.cpu().flatten()
        live = tags >= 0
        words = hot[1:].view(self.torch.int32).view(tags.numel(), -1)
        for col in (0, -1):
            if not self.torch.equal(words[:, col].contiguous().cpu()[live], tags[live]):
                raise RuntimeError(f"{self.name} gathered KV does not match final Hot tags")

    def diagnose(self, stream):
        """Drain each launch separately, outside graph capture and timing."""
        self.reset(prime=False)
        stream.synchronize()
        print(f"{self.name} logical={tuple(self.calls[0][0].shape)} source={tuple(self.calls[0][4].shape)}", flush=True)
        for step, call in enumerate(self.calls):
            try:
                self.op(*call)
                stream.synchronize()
            except RuntimeError:
                phase = "prime" if step < self.prime else "warmup"
                print(f"Failed: {self.name} {phase} step={step}", file=sys.stderr, flush=True)
                raise
        self.check()
        print(f"{self.name} counters=OK", flush=True)

    def check(self):
        # The kernel counts Host references, including duplicate MTP positions.
        # Misses are deduplicated per request. Check each request, including priming.
        a = self.args
        raw = self.errors.cpu().view(len(self.calls), a.requests, a.mtp + 1, 8)
        if raw[..., 0].any():
            raise RuntimeError(f"{self.name} resolver error: {raw[..., 0].tolist()}")
        actual = raw[..., 1:3].sum(dim=2).tolist()
        for step, rows in enumerate(actual):
            for req, (hits, misses) in enumerate(rows):
                if hits + misses != (a.mtp + 1) * a.topk or misses != self.expected[step][1]:
                    raise RuntimeError(
                        f"{self.name} step={step} req={req} hits={hits} misses={misses} "
                        f"expected_misses={self.expected[step][1]}"
                    )
        self.misses = sum(m for rows in actual[self.prime :] for _, m in rows)

    def prepare(self, stream, mode):
        if self.gather_only:
            self.build_plans()
        self.reset()
        self.run()
        stream.synchronize()
        if not self.gather_only:
            self.check()
        if mode == "graph":
            self.reset()
            stream.synchronize()
            self.graph = self.torch.npu.NPUGraph()
            with self.torch.npu.graph(self.graph, stream=stream):
                self.run()
            stream.synchronize()

    def trial(self, record):
        start = self.torch.npu.Event(enable_timing=True)
        end = self.torch.npu.Event(enable_timing=True)
        self.reset()
        start.record()
        if self.graph is None:
            self.run()
        else:
            self.graph.replay()
        end.record()
        end.synchronize()
        if record:
            self.samples.append(start.elapsed_time(end) * 1000 / len(self.measured))
        if not self.gather_only:
            self.check()


def compare(torch, args, trace, prime, refs, mode, nblocks, measure):
    q, k = args.mtp + 1, args.topk
    inputs = [torch.tensor(seq, dtype=torch.int32).view(q, k).repeat(args.requests, 1).to("npu:0") for seq in trace]
    with kv_payload(torch, args, nblocks, measure) as (gather, hot):
        runners = [
            Runner(torch, args, inputs, nblocks, ref, with_age, prime, measure, gather)
            for with_age, ref in zip((False, True), refs)
        ]
        return time_runners(torch, args, runners, mode, measure, hot)


def time_runners(torch, args, runners, mode, measure, hot):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    runner = None
    try:
        with torch.npu.stream(stream):
            for runner in runners:
                if args.diagnose:
                    runner.diagnose(stream)
                else:
                    runner.prepare(stream, mode)
            for trial in range(0 if args.diagnose else args.repeats + 2):
                for runner in runners if trial % 2 == 0 else runners[::-1]:
                    if trial == 0 and hot is not None:
                        hot.zero_()
                    runner.trial(trial >= 2)
                    if trial == 0 and hot is not None:
                        runner.check_payload(hot)
        if args.diagnose:
            return
        return [(median(r.samples), r.misses) for r in runners]
    except RuntimeError:
        if runner is not None:
            print(f"{measure} failure in {runner.name} ({mode})", file=sys.stderr, flush=True)
        maps = Path("/proc/self/maps")
        if maps.is_file():
            paths = sorted({line.split()[-1] for line in maps.read_text().splitlines() if "libcust_opapi.so" in line})
            print(f"Loaded custom op libraries: {paths}", file=sys.stderr, flush=True)
        raise
    finally:
        stream.synchronize()
        for runner in runners:
            if runner.graph is not None:
                runner.graph.reset()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--execution", choices=("graph", "eager", "both", "cpu"), default="graph")
    p.add_argument("--measure", choices=(*MEASURES, "all"), default="resolver", help="NPU work timed per round")
    p.add_argument("--row-bytes", type=int, choices=(656, 1152), default=656, help="packed KV bytes per Host row")
    p.add_argument("--memfabric", action="store_true", help="use MemFabric for Host mapping instead of native ACL")
    p.add_argument("--diagnose", action="store_true", help="synchronize each eager launch, no timing or graph capture")
    p.add_argument("--scenario", choices=("all", *SCENARIOS))
    p.add_argument(
        "--split-phases", action="store_true", help="time cold, mixed-hole and full-Hot phases of sliding traces"
    )
    p.add_argument("--prefill-hot", action="store_true", help="fill all Hot slots before timing the fixed-hit sweep")
    p.add_argument("--fixed-source", action="store_true", help="use the zero-hit source table size across the sweep")
    p.add_argument("--distinct", type=int, help="distinct Host tokens per fixed-hit round before MTP repetition")
    p.add_argument("--requests", type=int, nargs="+", default=[1], help="batch sizes, each from 1 to 64")
    p.add_argument("--mtp", type=int, default=3, choices=range(5))
    p.add_argument("--topk", type=int, default=2048, choices=(512, 1024, 2048))
    p.add_argument("--hot-size", type=int, default=10240)
    p.add_argument("--probation-age", type=int, default=4)
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--hit-rates", type=int, nargs="+", default=[0, 50, 90, 95, 99, 100])
    p.add_argument("--zipf-alpha", type=float, default=1.2, help="Zipf exponent (0 for uniform sampling)")
    p.add_argument("--zipf-size", type=int, default=32768, help="number of possible Host token IDs per request")
    p.add_argument("--zipf-seed", type=int, default=42, help="random seed for the Zipf trace")
    p.add_argument("--zipf-warmup", type=int, default=25, help="Zipf prime calls excluded from --rounds and metrics")
    a = p.parse_args()
    if a.measure != "resolver" and (a.execution == "cpu" or a.diagnose):
        p.error("KV timing requires --execution eager, graph or both without --diagnose")
    if a.diagnose:
        if a.execution == "cpu":
            p.error("--diagnose requires an NPU")
        a.execution = "eager"
    if not all(1 <= n <= 64 for n in a.requests):
        p.error("--requests must be between 1 and 64")
    if a.prefill_hot or a.distinct is not None or a.fixed_source:
        if a.scenario not in (None, "hit-rate-sweep"):
            p.error("--prefill-hot, --fixed-source and --distinct require --scenario hit-rate-sweep")
        a.scenario = "hit-rate-sweep"
    a.scenario = a.scenario or "all"
    if a.split_phases and a.scenario not in ("all", "sliding-window", "sliding-random"):
        p.error("--split-phases requires sliding-window or sliding-random")
    width = (a.mtp + 1) * a.topk
    if a.distinct is not None and not a.topk <= a.distinct <= width:
        p.error("require topk <= distinct <= (mtp+1)*topk")
    if not width <= a.hot_size < 32768 or a.hot_size % 512:
        p.error("hot-size must be divisible by 512, >= (mtp+1)*topk and < 32768")
    if not 0 <= a.probation_age <= 11 or not 1 <= a.rounds <= 256 or a.repeats < 1:
        p.error("require probation-age 0..11, rounds 1..256 and repeats >= 1")
    if not all(0 <= rate <= 100 for rate in a.hit_rates):
        p.error("hit-rates must be between 0 and 100")
    if a.scenario in ("zipf", "all") and not a.split_phases:
        if not np.isfinite(a.zipf_alpha) or a.zipf_alpha < 0 or a.zipf_seed < 0:
            p.error("require finite zipf-alpha >= 0 and zipf-seed >= 0")
        if not a.topk <= a.zipf_size <= 1 << 24 or not 0 <= a.zipf_warmup <= 256:
            p.error("require topk <= zipf-size <= 2^24 and zipf-warmup 0..256")
    torch = None if a.execution == "cpu" else load_npu(a)
    print(
        f"mtp={a.mtp} topk={a.topk} hot={a.hot_size} P={a.probation_age} rounds={a.rounds} repeats={a.repeats}",
        flush=True,
    )
    if a.diagnose:
        print("Synchronous eager diagnostics only, no timing or graph capture")
    else:
        print("CPU reference only" if torch is None else f"measure={a.measure} median us/call (one batch)")
    print("hit=distinct Host hit rate after MTP deduplication; raw_hit=resolver reference hit rate")
    for requests in a.requests:
        batch = copy(a)
        batch.requests = requests
        run_batch(torch, batch)


def run_batch(torch, a):
    width = (a.mtp + 1) * a.topk
    for label, pct, trace, prime, source_tokens in benchmark_cases(a):
        source_cols = (source_tokens + 127) // 128
        if torch is not None and (1 + a.requests * source_cols) * 128 > 1 << 24:
            limit = ((1 << 17) - 1) // source_cols
            raise SystemExit(
                f"{label} exceeds the cooperative Host row limit (2^24). "
                f"Reduce --rounds or use at most {limit} requests for this trace."
            )
        measured = len(trace) - prime
        sweep_info = ""
        if label == "zipf":
            sweep_info = f" alpha={a.zipf_alpha} size={a.zipf_size} seed={a.zipf_seed}"
        if a.split_phases or label == "zipf":
            sweep_info += f" prime_calls={prime} timed_calls={measured}"
        refs = [reference(trace, a.hot_size, p_age) for p_age in (None, a.probation_age)]
        distinct = a.requests * sum(x for x, _ in refs[0][prime:])
        total = a.requests * measured * width
        if pct is not None:
            unique = a.distinct or width
            expected = (unique, unique - round(unique * pct / 100))
            filled = a.hot_size if a.prefill_hot else unique
            sweep_info = f" prefill={filled} distinct={unique} prime_calls={prime}"
            for ref in refs:
                if sum(m for _, m in ref[:prime]) != filled or any(row != expected for row in ref[prime:]):
                    raise RuntimeError("Fixed-hit trace failed validation.")
        modes = ("eager", "graph") if a.execution == "both" else [a.execution]
        measures = MEASURES if a.measure == "all" else [a.measure]
        for mode, measure in product(modes, measures):
            if torch is None:
                rows = [(None, a.requests * sum(m for _, m in ref[prime:])) for ref in refs]
            else:
                if a.diagnose:
                    print(f"Checking requests={a.requests} {label}", flush=True)
                rows = compare(torch, a, trace, prime, refs, mode, source_cols, measure)
                if a.diagnose:
                    continue
            info = sweep_info
            if torch is not None:
                info += f" measure={measure}"
                if measure != "resolver":
                    info += f" row_bytes={a.row_bytes}"
            (lru, lm), (rp, rm) = rows
            timing = (
                ""
                if lru is None
                else f" LRU={lru:.2f}us RPLRU={rp:.2f}us delta={rp - lru:+.2f}us ({(rp / lru - 1) * 100:+.2f}%)"
            )
            print(
                f"{mode} {label}{timing} requests={a.requests} lookups={distinct} misses(L/R)={lm}/{rm} "
                f"hit(L/R)={1 - lm / distinct:.2%}/{1 - rm / distinct:.2%} "
                f"gain={(lm - rm) * 100 / distinct:+.2f}pp "
                f"raw_hit(L/R)={1 - lm / total:.2%}/{1 - rm / total:.2%}{info}",
                flush=True,
            )


if __name__ == "__main__":
    main()
