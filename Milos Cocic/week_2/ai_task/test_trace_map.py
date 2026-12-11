"""Testovi za trace_map.py na sintetičkim trace-ovima u formatu koji pravi
torch.profiler (export_chrome_trace): 'X' događaji sa cat = cpu_op / user_annotation /
cuda_runtime / kernel / gpu_memcpy i args['correlation'] koji povezuje launch sa kernelom."""
import json

import pytest

import trace_map as tm

HOST = dict(pid=100, tid=1)


def X(name, cat, ts, dur, pid, tid, **args):
    return {"ph": "X", "name": name, "cat": cat, "ts": ts, "dur": dur, "pid": pid, "tid": tid, "args": args}


def dev(name, ts, dur, corr, stream=7, cat="kernel", **extra):
    return X(name, cat, ts, dur, 0, stream, correlation=corr, stream=stream, **extra)


def korak_trace():
    """Primer iz Oblasti 6: 1_matmul, 2_pointwise (cos.cos), 3_item (sum + .item())."""
    ev = [
        # 1_matmul: aten::matmul -> aten::mm -> cudaLaunchKernel -> GEMM kernel
        X("1_matmul", "user_annotation", 0, 40, **HOST),
        X("aten::matmul", "cpu_op", 2, 35, **HOST),
        X("aten::mm", "cpu_op", 5, 30, **HOST),
        X("cudaLaunchKernel", "cuda_runtime", 10, 8, correlation=1, **HOST),
        dev("turing_fp16_s1688gemm_fp16_128x128", 20, 300, 1, grid=[8, 8, 1], block=[256, 1, 1]),
        # 2_pointwise: dva aten::cos -> dva elementwise kernela
        X("2_pointwise", "user_annotation", 50, 40, **HOST),
        X("aten::cos", "cpu_op", 52, 15, **HOST),
        X("cudaLaunchKernelExC", "cuda_runtime", 55, 6, correlation=2, **HOST),
        X("aten::cos", "cpu_op", 70, 15, **HOST),
        X("cuLaunchKernel", "cuda_driver", 73, 6, correlation=3, **HOST),
        dev("vectorized_elementwise_kernel<cos>", 330, 50, 2),
        dev("vectorized_elementwise_kernel<cos>", 380, 50, 3),
        # 3_item: aten::sum -> reduce; aten::item -> _local_scalar_dense -> memcpy DtoH + sync
        X("3_item", "user_annotation", 100, 400, **HOST),
        X("aten::sum", "cpu_op", 102, 15, **HOST),
        X("cudaLaunchKernel", "cuda_runtime", 105, 6, correlation=4, **HOST),
        X("aten::item", "cpu_op", 120, 370, **HOST),
        X("aten::_local_scalar_dense", "cpu_op", 122, 365, **HOST),
        X("cudaMemcpyAsync", "cuda_runtime", 125, 5, correlation=5, **HOST),
        X("cudaStreamSynchronize", "cuda_runtime", 131, 350, **HOST),
        dev("reduce_kernel<sum>", 430, 40, 4),
        dev("Memcpy DtoH (Device -> Pageable)", 470, 3, 5, cat="gpu_memcpy"),
        # ne-'X' događaji (flow, metadata) moraju biti ignorisani
        {"ph": "s", "name": "ac2g", "id": 1, "ts": 10, "pid": 100, "tid": 1},
        {"ph": "M", "name": "process_name", "pid": 0, "args": {"name": "GPU 0"}},
    ]
    return {"traceEvents": ev}


def small_kernels_trace(n=50, host_us=10.0, kernel_us=3.0):
    """Overhead-bound slučaj: host 10 us po launch-u, kernel 3 us (kao simulacija iz Oblasti 6)."""
    ev, t_dev = [], 0.0
    for i in range(n):
        h = i * host_us
        ev.append(X("aten::add", "cpu_op", h, host_us * 0.9, **HOST))
        ev.append(X("cudaLaunchKernel", "cuda_runtime", h + 1, host_us * 0.8, correlation=i, **HOST))
        start = max(h + host_us, t_dev)
        ev.append(dev("elementwise_add", start, kernel_us, i))
        t_dev = start + kernel_us
    return {"traceEvents": ev}


def big_kernels_trace(n=6, host_us=10.0, kernel_us=200.0):
    ev, t_dev = [], 0.0
    for i in range(n):
        h = i * host_us
        ev.append(X("aten::mm", "cpu_op", h, host_us * 0.9, **HOST))
        ev.append(X("cudaLaunchKernel", "cuda_runtime", h + 1, host_us * 0.8, correlation=i, **HOST))
        start = max(h + host_us, t_dev)
        ev.append(dev("gemm", start, kernel_us, i))
        t_dev = start + kernel_us
    return {"traceEvents": ev}


# --------------------------------------------------------------------------- mapiranje

def test_load_ignores_non_complete_events():
    ev = tm.load_events(korak_trace())
    assert all(isinstance(e, tm.Event) for e in ev)
    assert not any(e.name in ("ac2g", "process_name") for e in ev)


def test_matmul_chain_annotation_top_leaf_runtime_kernel():
    rows = tm.build_mapping(tm.load_events(korak_trace()))
    gemm = next(r for r in rows if "gemm" in r.device_op)
    assert gemm.annotation == "1_matmul"
    assert gemm.top_op == "aten::matmul"      # ono što piše u Python kodu (a @ b)
    assert gemm.leaf_op == "aten::mm"         # ko je stvarno pokrenuo kernel
    assert gemm.runtime == "cudaLaunchKernel"
    assert gemm.grid == [8, 8, 1] and gemm.block == [256, 1, 1]


def test_each_cos_maps_to_its_own_launch_variant():
    rows = tm.build_mapping(tm.load_events(korak_trace()))
    cos = [r for r in rows if "cos" in r.device_op]
    assert [r.runtime for r in cos] == ["cudaLaunchKernelExC", "cuLaunchKernel"]
    assert all(r.annotation == "2_pointwise" and r.leaf_op == "aten::cos" for r in cos)


def test_item_maps_to_dtoh_copy_and_sync_is_counted():
    ev = tm.load_events(korak_trace())
    rows = tm.build_mapping(ev)
    cp = next(r for r in rows if r.kind == "gpu_memcpy")
    assert cp.top_op == "aten::item" and cp.leaf_op == "aten::_local_scalar_dense"
    assert cp.runtime == "cudaMemcpyAsync" and cp.annotation == "3_item"
    s = tm.summarize(ev, rows)
    assert s.n_dtoh == 1 and s.n_htod == 0 and s.n_syncs == 1


def test_launch_count_covers_all_launch_variants():
    s = tm.summarize(tm.load_events(korak_trace()))
    assert s.n_launches == 4                  # 2x cudaLaunchKernel + ExC + cuLaunchKernel
    assert s.n_kernels == 4 and s.n_unmapped == 0


def test_device_op_without_runtime_is_reported_not_dropped():
    t = korak_trace()
    t["traceEvents"].append(dev("orphan_kernel", 600, 10, corr=999))
    rows = tm.build_mapping(tm.load_events(t))
    orphan = next(r for r in rows if r.device_op == "orphan_kernel")
    assert orphan.runtime is None and orphan.top_op is None
    assert tm.summarize(tm.load_events(t), rows).n_unmapped == 1


def test_ops_on_other_host_thread_are_not_matched():
    t = {"traceEvents": [
        X("aten::mm", "cpu_op", 0, 100, pid=100, tid=2),            # druga nit: ne sme da se upari
        X("cudaLaunchKernel", "cuda_runtime", 10, 5, correlation=1, **HOST),
        dev("gemm", 20, 50, 1),
    ]}
    row = tm.build_mapping(tm.load_events(t))[0]
    assert row.runtime == "cudaLaunchKernel" and row.leaf_op is None


# --------------------------------------------------------------------------- metrike

def test_busy_is_union_across_streams_not_sum():
    t = {"traceEvents": [
        X("cudaLaunchKernel", "cuda_runtime", 0, 1, correlation=1, **HOST),
        X("cudaLaunchKernel", "cuda_runtime", 1, 1, correlation=2, **HOST),
        dev("a", 10, 100, 1, stream=7),
        dev("b", 60, 100, 2, stream=8),          # preklapa se sa 'a' (drugi stream)
    ]}
    s = tm.summarize(tm.load_events(t))
    assert s.kernel_sum_us == pytest.approx(200)
    assert s.gpu_busy_us == pytest.approx(150)   # unija [10, 160]
    assert s.span_us == pytest.approx(160)


def test_gaps_are_measured_per_stream():
    t = {"traceEvents": [
        dev("a", 0, 10, 1, stream=7), dev("b", 30, 10, 2, stream=7),     # praznina 20 na streamu 7
        dev("c", 5, 10, 3, stream=8), dev("d", 15, 10, 4, stream=8),     # bez praznine na streamu 8
    ]}
    s = tm.summarize(tm.load_events(t))
    assert s.gap_median_us == pytest.approx(20) and s.gap_p90_us == pytest.approx(20)


def test_overhead_bound_hint_for_small_kernels():
    s = tm.summarize(tm.load_events(small_kernels_trace()))
    assert s.gpu_busy_frac < 0.5
    assert s.gap_median_us == pytest.approx(7.0)          # host 10 us - kernel 3 us
    assert "OVERHEAD" in s.regime_hint


def test_gpu_bound_hint_for_big_kernels():
    s = tm.summarize(tm.load_events(big_kernels_trace()))
    assert s.gpu_busy_frac > 0.95
    assert s.regime_hint.startswith("GPU-bound")


def test_empty_device_trace_is_handled():
    s = tm.summarize(tm.load_events({"traceEvents": [X("aten::add", "cpu_op", 0, 5, **HOST)]}))
    assert s.n_kernels == 0 and s.gpu_busy_frac == 0 and "nema operacija" in s.regime_hint


# --------------------------------------------------------------------------- checklista i ispis

def test_checklist_flags_problems_from_trace():
    s = tm.summarize(tm.load_events(small_kernels_trace()))
    items = dict((t, st) for st, t in tm.checklist(s))
    busy = next(t for t in items if t.startswith("GPU zauzet"))
    assert items[busy] == "!"
    gap = next(t for t in items if t.startswith("praznine na istom streamu"))
    assert items[gap] == "OK"                            # sve praznine 7 us < prag 10 us
    assert len([t for t in items if items[t] == "·"]) >= len(tm.STATIC_CHECKLIST)


def test_checklist_flags_dtoh_copy():
    s = tm.summarize(tm.load_events(korak_trace()))
    assert any(st == "!" and "device->host" in t for st, t in tm.checklist(s))


def test_report_and_file_roundtrip(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text(json.dumps(korak_trace()))
    rows, s, text = tm.analyze(str(p))
    assert len(rows) == 5
    for needed in ("1_matmul", "aten::matmul", "cudaLaunchKernel", "CHECKLISTA", "hipoteza"):
        assert needed in text


def test_per_annotation_totals():
    agg = tm.per_annotation(tm.build_mapping(tm.load_events(korak_trace())))
    assert agg["1_matmul"] == {"n": 1, "device_us": 300}
    assert agg["2_pointwise"] == {"n": 2, "device_us": 100}
    assert agg["3_item"]["n"] == 2


def test_rare_big_gaps_are_flagged_even_when_median_is_small():
    """Slučaj sa T4: unutar koraka kerneli idu bez praznina, a između koraka (.item()) GPU dugo čeka."""
    ev, t, corr = [], 0.0, 0
    for step in range(5):
        for _ in range(4):                               # 4 kernela zaredom, praznina 1 us
            ev.append(dev("k", t, 50, corr)); corr += 1; t += 51
        t += 800                                         # host u .item() + sledeći launch: GPU čeka
    s = tm.summarize(tm.load_events({"traceEvents": ev}))
    assert s.gap_median_us == pytest.approx(1.0)
    assert s.gap_max_us == pytest.approx(801.0)
    assert s.gap_total_us == pytest.approx(15 * 1.0 + 4 * 801.0)
    gap_item = next((st, t_) for st, t_ in tm.checklist(s) if t_.startswith("praznine na istom streamu"))
    assert gap_item[0] == "!"                            # median 1 us, ali max 801 us -> zastavica


def test_syncs_are_counted_by_name():
    s = tm.summarize(tm.load_events({"traceEvents": [
        X("cudaStreamSynchronize", "cuda_runtime", 0, 5, **HOST),
        X("cudaStreamSynchronize", "cuda_runtime", 10, 5, **HOST),
        X("cudaDeviceSynchronize", "cuda_runtime", 20, 5, **HOST),
    ]}))
    assert s.syncs_by_name == {"cudaStreamSynchronize": 2, "cudaDeviceSynchronize": 1}
    assert s.idle_us == pytest.approx(s.span_us)         # nema rada na uređaju -> ceo prozor besposlen
