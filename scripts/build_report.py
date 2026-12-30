#!/usr/bin/env python3
"""
Builds deterministic paper-grade summary statistics (median, IQR, 95% bootstrap CI),
mobile-readable SVG charts (390 px safe), and verifies per-record quality sums
directly from raw evidence JSON files.
"""
import hashlib, html, json, math, pathlib, random, re, statistics, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def median_ci_iqr(values: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    n = len(xs)
    if n == 0:
        return {"n": 0, "median": None, "iqr": None, "min": None, "max": None, "ci95_lo": None, "ci95_hi": None}
    med = statistics.median(xs)
    q1 = statistics.quantiles(xs, n=4, method="inclusive")[0] if n >= 2 else xs[0]
    q3 = statistics.quantiles(xs, n=4, method="inclusive")[2] if n >= 2 else xs[-1]
    iqr = q3 - q1
    rng = random.Random(seed)
    boots = sorted(statistics.median(rng.choices(xs, k=n)) for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n": n,
        "median": round(med, 2),
        "iqr": round(iqr, 2),
        "min": round(xs[0], 2),
        "max": round(xs[-1], 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
    }


def parse_lv4_buffers(step5: dict) -> dict:
    out = {}
    for b in step5.get("buffer_audits", []):
        lbl = b["label"]
        rec = {
            "ctx": b["ctx"], "kv": f"{b['ctk']}/{b['ctv']}",
            "moe_mib": b["moe_mib"], "pool_mib": b["pool_mib"],
            "gpu_used_mib": b["gpu_at_ready"]["used"], "gpu_free_mib": b["gpu_at_ready"]["free"],
            "kv_cuda0_mib": 0.0, "kv_host_mib": 0.0, "idx_cuda0_mib": 0.0,
            "pool_cuda0_mib": 0.0, "compute_cuda0_mib": 0.0,
        }
        for line in b.get("buffer_lines", []):
            m = re.search(r"CUDA0\s+KV buffer size\s*=\s*([0-9.]+)\s*MiB", line)
            if m and "draft" not in line.lower() and float(m.group(1)) > 50:
                val = float(m.group(1))
                if rec["kv_cuda0_mib"] == 0.0 and rec["kv_host_mib"] == 0.0:
                    rec["kv_cuda0_mib"] = val
                else:
                    rec["idx_cuda0_mib"] = val
            m = re.search(r"CUDA_Host\s+KV buffer size\s*=\s*([0-9.]+)\s*MiB", line)
            if m:
                rec["kv_host_mib"] = float(m.group(1))
            m = re.search(r"CUDA0\s+IDX buffer size\s*=\s*([0-9.]+)\s*MiB", line)
            if m:
                rec["idx_cuda0_mib"] = float(m.group(1))
            m = re.search(r"CUDA0\s+flat KV pool buffer size\s*=\s*([0-9.]+)\s*MiB", line)
            if m:
                rec["pool_cuda0_mib"] = float(m.group(1))
            m = re.search(r"CUDA0\s+compute buffer size\s*=\s*([0-9.]+)\s*MiB", line)
            if m and float(m.group(1)) > 100:
                rec["compute_cuda0_mib"] = float(m.group(1))
        rec["trunk_kv_idx_pool_cuda0_mib"] = round(
            rec["kv_cuda0_mib"] + rec["idx_cuda0_mib"] + rec["pool_cuda0_mib"], 2
        )
        out[lbl] = rec
    return out


def render_horizontal_bar_svg(title: str, subtitle: str, rows: list[tuple[str, float, str, str]], unit: str) -> str:
    """Renders a deterministic, responsive SVG (viewBox 680xH) legible down to 390 px mobile width."""
    max_val = max((v for _, v, _, _ in rows if v is not None), default=1.0) * 1.18
    row_h = 44
    top_pad = 64
    bot_pad = 28
    h = top_pad + len(rows) * row_h + bot_pad
    label_w = 180
    bar_x = label_w + 10
    bar_max_w = 270
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {h}" width="680" height="{h}" role="img" aria-label="{html.escape(title)}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="10"/>',
        f'<text x="20" y="28" fill="#f8fafc" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="16" font-weight="700">{html.escape(title)}</text>',
        f'<text x="20" y="48" fill="#94a3b8" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="12">{html.escape(subtitle)}</text>',
    ]
    for idx, (label, val, note, color) in enumerate(rows):
        y = top_pad + idx * row_h
        w = max(2.0, (val / max_val) * bar_max_w) if max_val > 0 else 2.0
        lines.append(f'<text x="{label_w}" y="{y + 22}" text-anchor="end" fill="#e2e8f0" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="13" font-weight="600">{html.escape(label)}</text>')
        lines.append(f'<rect x="{bar_x}" y="{y + 6}" width="{w:.1f}" height="24" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{bar_x + w + 8:.1f}" y="{y + 22}" fill="#f8fafc" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="12" font-weight="600">{val:.2f} {html.escape(unit)} {html.escape(note)}</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_all_svgs(summary: dict) -> dict[str, str]:
    pa = summary["part_a"]
    lv4 = summary["lv4_buffers"]
    return {
        "decode_speed.svg": render_horizontal_bar_svg(
            "Decode Throughput (Median tok/s, 5 Fresh Repeats)",
            "RTX 3080 10 GB | Qwen4-35B-A3B Q4_K_M + DFlash-2 | Higher is better",
            [
                ("stock-128k (pool=0)", pa["stock-128k"]["turn1_decode_tps"]["median"], f"(IQR {pa['stock-128k']['turn1_decode_tps']['iqr']})", "#64748b"),
                ("flat-128k (same moe)", pa["flat-128k-same-moe"]["turn1_decode_tps"]["median"], f"(IQR {pa['flat-128k-same-moe']['turn1_decode_tps']['iqr']})", "#38bdf8"),
                ("flat-128k (reinvest)", pa["flat-128k-reinvest"]["turn1_decode_tps"]["median"], f"(IQR {pa['flat-128k-reinvest']['turn1_decode_tps']['iqr']})", "#22c55e"),
                ("live-256k (q4/q4)", pa["live-256k-q4"]["turn1_decode_tps"]["median"], f"(IQR {pa['live-256k-q4']['turn1_decode_tps']['iqr']})", "#f59e0b"),
                ("flat-256k (q8/q4)", pa["flat-256k-q8q4"]["turn1_decode_tps"]["median"], f"(IQR {pa['flat-256k-q8q4']['turn1_decode_tps']['iqr']})", "#10b981"),
            ],
            "tok/s",
        ),
        "prefill_speed.svg": render_horizontal_bar_svg(
            "Cold Prefill Throughput (Median tok/s, 5 Fresh Repeats)",
            "Step 5 multi-group prefill batching | 105K (128K) & 190K (256K) fresh books",
            [
                ("stock-128k (pool=0)", pa["stock-128k"]["turn1_prefill_tps"]["median"], "", "#64748b"),
                ("flat-128k (same moe)", pa["flat-128k-same-moe"]["turn1_prefill_tps"]["median"], "", "#38bdf8"),
                ("flat-128k (reinvest)", pa["flat-128k-reinvest"]["turn1_prefill_tps"]["median"], "", "#22c55e"),
                ("live-256k (q4/q4)", pa["live-256k-q4"]["turn1_prefill_tps"]["median"], "", "#f59e0b"),
                ("flat-256k (q8/q4)", pa["flat-256k-q8q4"]["turn1_prefill_tps"]["median"], "", "#10b981"),
            ],
            "tok/s",
        ),
        "vram_scaling.svg": render_horizontal_bar_svg(
            "GPU KV + Indexer + Flat Pool VRAM (MiB, -lv 4 Measured)",
            "Lower is better | Freed VRAM reinvested into --moe-cache-mib",
            [
                ("Standard 128K q8/q4", lv4["flat-off-128k"]["trunk_kv_idx_pool_cuda0_mib"], "(pool=0)", "#64748b"),
                ("Flat Pool 128K q8/q4", lv4["flat-128k"]["trunk_kv_idx_pool_cuda0_mib"], "(pool=112)", "#22c55e"),
                ("Standard 256K q8/q4*", 2760.0, "(calculated 2x)", "#ef4444"),
                ("Flat Pool 256K q8/q4", lv4["flat-256k"]["trunk_kv_idx_pool_cuda0_mib"], "(pool=112)", "#10b981"),
            ],
            "MiB",
        ),
    }


def compute_summary(paper: dict, step5: dict, root: pathlib.Path = ROOT) -> dict:
    ev_dir = root / "evidence"
    part_a_by_arm = {}
    excluded_runs = []
    for run in paper.get("part_a_runs", []):
        if run.get("excluded"):
            excluded_runs.append({"arm": run["arm"], "round": run["round"], "reason": run.get("exclude_reason")})
            continue
        part_a_by_arm.setdefault(run["arm"], []).append(run)

    arm_stats = {}
    for arm_id, runs in part_a_by_arm.items():
        t1_pp = [r["turn1"]["prompt_tps"] for r in runs]
        t1_dec = [r["turn1"]["decode_tps"] for r in runs]
        t1_wall = [r["turn1"]["wall_s"] for r in runs]
        t2_dec = [r["turn2_cached"]["decode_tps"] for r in runs]
        t2_wall = [r["turn2_cached"]["wall_s"] for r in runs]
        min_free = [r["conditions"]["min_free_mib"] for r in runs]
        max_used = [r["conditions"]["max_used_mib"] for r in runs]
        max_temp = [r["conditions"]["max_temp_c"] for r in runs]
        t1_needles = sum(r["turn1"]["needles_in_content"] for r in runs)
        t1_needles_tot = sum(r["turn1"]["needles_total"] for r in runs)
        t2_needles = sum(r["turn2_cached"]["needles_in_content"] for r in runs)
        t2_needles_tot = sum(r["turn2_cached"]["needles_total"] for r in runs)
        arm_stats[arm_id] = {
            "repeats": len(runs),
            "prompt_tokens_med": int(statistics.median(r["turn1"]["prompt_tokens"] for r in runs)),
            "turn1_prefill_tps": median_ci_iqr(t1_pp),
            "turn1_decode_tps": median_ci_iqr(t1_dec),
            "turn1_wall_s": median_ci_iqr(t1_wall),
            "turn2_cached_decode_tps": median_ci_iqr(t2_dec),
            "turn2_cached_wall_s": median_ci_iqr(t2_wall),
            "min_free_mib": min(min_free),
            "max_used_mib": max(max_used),
            "max_temp_c": max(max_temp),
            "turn1_needles": f"{t1_needles}/{t1_needles_tot}",
            "turn2_needles": f"{t2_needles}/{t2_needles_tot}",
            "all_vram_floor_ok": all(r["conditions"]["vram_floor_ok"] for r in runs),
        }

    ratios = {}
    def add_ratio(key, num_arm, den_arm, metric):
        a = arm_stats.get(num_arm, {}).get(metric, {}).get("median")
        b = arm_stats.get(den_arm, {}).get(metric, {}).get("median")
        if a and b:
            ratios[key] = {
                "num": a, "den": b,
                "pct_delta": round(((a - b) / b) * 100.0, 1),
                "ratio": round(a / b, 3),
            }
    add_ratio("128k_reinvest_vs_stock_decode", "flat-128k-reinvest", "stock-128k", "turn1_decode_tps")
    add_ratio("128k_reinvest_vs_stock_prefill", "flat-128k-reinvest", "stock-128k", "turn1_prefill_tps")
    add_ratio("128k_same_moe_vs_stock_decode", "flat-128k-same-moe", "stock-128k", "turn1_decode_tps")
    add_ratio("128k_same_moe_vs_stock_prefill", "flat-128k-same-moe", "stock-128k", "turn1_prefill_tps")
    add_ratio("256k_flat_vs_live_decode", "flat-256k-q8q4", "live-256k-q4", "turn1_decode_tps")
    add_ratio("256k_flat_vs_live_prefill", "flat-256k-q8q4", "live-256k-q4", "turn1_prefill_tps")

    # Part B + C quality & parity — INDEPENDENTLY recomputed from per-prompt & per-coding pass flags
    bc_summary = {}
    bc_arms = paper.get("part_bc_arms", {})
    for arm_id, data in bc_arms.items():
        by_dom = {}
        recomp_p50_pass = 0
        prompts_list = data.get("prompts_50", [])
        for item in prompts_list:
            d = item["domain"]
            by_dom.setdefault(d, {"pass": 0, "total": 0})
            by_dom[d]["total"] += 1
            if bool(item["pass"]):
                by_dom[d]["pass"] += 1
                recomp_p50_pass += 1
        recomp_p50_total = len(prompts_list)
        if data.get("prompts_50_passed") != recomp_p50_pass or data.get("prompts_50_total") != recomp_p50_total:
            raise ValueError(
                f"Part B aggregate mismatch for {arm_id}: stored {data.get('prompts_50_passed')}/{data.get('prompts_50_total')} "
                f"!= recomputed {recomp_p50_pass}/{recomp_p50_total}"
            )

        coding_list = data.get("coding_5", [])
        recomp_c5_pass = sum(1 for c in coding_list if bool(c["pass"]))
        recomp_c5_total = len(coding_list)
        if data.get("coding_5_passed") != recomp_c5_pass or data.get("coding_5_total") != recomp_c5_total:
            raise ValueError(
                f"Part C aggregate mismatch for {arm_id}: stored {data.get('coding_5_passed')}/{data.get('coding_5_total')} "
                f"!= recomputed {recomp_c5_pass}/{recomp_c5_total}"
            )

        bc_summary[arm_id] = {
            "prompts_50_passed": recomp_p50_pass,
            "prompts_50_total": recomp_p50_total,
            "by_domain": by_dom,
            "coding_5_passed": recomp_c5_pass,
            "coding_5_total": recomp_c5_total,
            "coding_5_detail": {c["id"]: bool(c["pass"]) for c in coding_list},
            "min_free_mib": data["conditions"]["min_free_mib"],
        }

    def parity_pair(a_id, b_id):
        if a_id not in bc_arms or b_id not in bc_arms:
            return None
        pa = {x["id"]: x for x in bc_arms[a_id]["prompts_50"]}
        pb = {x["id"]: x for x in bc_arms[b_id]["prompts_50"]}
        exact = 0
        same_grade = 0
        diffs = []
        for pid, xa in pa.items():
            xb = pb[pid]
            if xa["reply_sha256"] == xb["reply_sha256"]:
                exact += 1
            else:
                diffs.append({"id": pid, "a_pass": bool(xa["pass"]), "b_pass": bool(xb["pass"])})
            if bool(xa["pass"]) == bool(xb["pass"]):
                same_grade += 1
        return {"total": len(pa), "exact_byte_match": exact, "same_grade": same_grade, "diff_count": len(diffs), "diffs": diffs}

    parity = {
        "128k_flat_vs_stock": parity_pair("stock-128k", "flat-128k-reinvest"),
        "256k_flat_vs_live": parity_pair("live-256k-q4", "flat-256k-q8q4"),
    }

    lv4 = parse_lv4_buffers(step5)
    vram_growth_mib = None
    vram_growth_pct_of_std = None
    if "flat-128k" in lv4 and "flat-256k" in lv4:
        vram_growth_mib = round(lv4["flat-256k"]["trunk_kv_idx_pool_cuda0_mib"] - lv4["flat-128k"]["trunk_kv_idx_pool_cuda0_mib"], 2)
        vram_growth_pct_of_std = round((vram_growth_mib / 1380.0) * 100.0, 2)

    multi_hw = {}
    turing_path = ev_dir / "rtx2060-sm75.json"
    if turing_path.exists():
        turing = json.loads(turing_path.read_text(encoding="utf-8"))
        multi_hw["rtx2060_6gb_sm75_linux"] = {
            "gpu": turing.get("gpu_before", {}).get("name"),
            "vram_mib": turing.get("gpu_before", {}).get("total_mib"),
            "driver": turing.get("gpu_before", {}).get("driver"),
            "cuda_unit_test_passed": turing.get("cuda_unit_test", {}).get("passed"),
            "arms": {
                a["arm"]: {
                    "ctx": a["ctx"], "pool_arg": a["pool_arg"], "moe_mib": a["moe_mib"],
                    "prompt_tokens": a.get("prompt_tokens"),
                    "prompt_tps": a["prompt_tps"], "decode_tps": a["decode_tps"],
                    "min_free_mib": a["min_free_mib"], "max_used_mib": a["max_used_mib"],
                    "needles_in_content": a["needles_in_content"],
                } for a in turing.get("arms", [])
            },
        }
    l4_path = ev_dir / "l4-sm89-512k.json"
    if l4_path.exists():
        l4 = json.loads(l4_path.read_text(encoding="utf-8"))
        multi_hw["l4_24gb_sm89_linux"] = {
            "gpu": l4.get("gpu", {}).get("name"),
            "vram_mib": l4.get("gpu", {}).get("total_mib"),
            "driver": l4.get("gpu", {}).get("driver"),
            "cuda_unit_test_passed": l4.get("cuda_unit_test", {}).get("passed"),
            "cpu_unit_test_passed": l4.get("cpu_unit_test", {}).get("passed"),
            "arms": {
                a["arm"]: {
                    "ctx": a["ctx"], "pool_arg": a["pool_arg"], "moe_mib": a["moe_mib"],
                    "prompt_tokens": a.get("prompt_tokens"),
                    "prompt_tps": a["prompt_tps"], "decode_tps": a["decode_tps"],
                    "min_free_mib": a["min_free_mib"], "max_used_mib": a["max_used_mib"],
                    "needles_in_content": a["needles_in_content"],
                } for a in l4.get("arms", [])
            },
        }

    return {
        "plan_sha256": paper.get("plan_sha256"),
        "prompts_50_sha256": paper.get("prompts_50_sha256"),
        "excluded_runs": excluded_runs,
        "lv4_buffers": lv4,
        "vram_growth_128k_to_256k_mib": vram_growth_mib,
        "vram_growth_pct_of_standard_q8q4": vram_growth_pct_of_std,
        "part_a": arm_stats,
        "ratios": ratios,
        "part_bc": bc_summary,
        "parity": parity,
        "multi_hardware": multi_hw,
    }


def render_parity_diffs_md(paper: dict) -> str:
    """Generates a deterministic, exhaustive audit of every differing Part B reply directly from raw JSON."""
    bc_arms = paper.get("part_bc_arms", {})
    lines = [
        "# Exhaustive Part B Output-Parity Diff Audit",
        "",
        "Generated deterministically from [`evidence/paper-bench.json`](paper-bench.json). Accounts for **every** prompt where `reply_sha256` differed between arms (`36/50` on `stock-128k` vs `flat-128k-reinvest`; `38/50` on `live-256k-q4` vs `flat-256k-q8q4`), alongside exact token lengths, first differing character offset, and automated grader outputs.",
        "",
        "> **Scope Note:** All `grade_flip` and `both_fail` replies were inspected by eye in full (`README.md` Section 4.3). For `both_pass` replies (`30` at 128K, `32` at 256K), automated grading confirms identical expected numeric answers (GSM8K), choice labels (ARC-Challenge), or unit-test exits (HumanEval); prose style/verbosity differences within `both_pass` replies were not manually scored for stylistic preference.",
        "",
    ]
    for title, a_id, b_id in [
        ("1. `stock-128k` vs `flat-128k-reinvest`", "stock-128k", "flat-128k-reinvest"),
        ("2. `live-256k-q4` vs `flat-256k-q8q4`", "live-256k-q4", "flat-256k-q8q4"),
    ]:
        pa = {x["id"]: x for x in bc_arms[a_id]["prompts_50"]}
        pb = {x["id"]: x for x in bc_arms[b_id]["prompts_50"]}
        exact = sum(1 for pid in pa if pa[pid]["reply_sha256"] == pb[pid]["reply_sha256"])
        rows = []
        counts = {"BOTH_PASS": 0, "BOTH_FAIL": 0, "FLIP": 0}
        for pid, xa in pa.items():
            xb = pb[pid]
            if xa["reply_sha256"] == xb["reply_sha256"]:
                continue
            ta, tb = xa.get("reply_text", ""), xb.get("reply_text", "")
            first_diff = 0
            for ca, cb in zip(ta, tb):
                if ca != cb:
                    break
                first_diff += 1
            cat = "FLIP" if bool(xa["pass"]) != bool(xb["pass"]) else ("BOTH_PASS" if bool(xa["pass"]) else "BOTH_FAIL")
            counts[cat] += 1
            ga = xa.get("grade_detail") or {}
            gb = xb.get("grade_detail") or {}
            if xa["domain"] == "code_humaneval":
                a_sig = f"exit={ga.get('exit_code')}"
                b_sig = f"exit={gb.get('exit_code')}"
            else:
                a_sig = f"got={ga.get('extracted')} (exp={ga.get('expected')})"
                b_sig = f"got={gb.get('extracted')} (exp={gb.get('expected')})"
            rows.append(
                f"| `{pid}` | `{xa['domain']}` | **{cat}** | `{xa['predicted_tokens']} -> {xb['predicted_tokens']}` | `{first_diff}` | `{a_sig}` | `{b_sig}` |"
            )
        lines.extend([
            f"## {title}",
            "",
            f"- **Exact byte-for-byte matches:** `{exact}/50`",
            f"- **Differing replies accounted for:** `{len(rows)}/50` (`{counts['BOTH_PASS']}` `BOTH_PASS`, `{counts['BOTH_FAIL']}` `BOTH_FAIL`, `{counts['FLIP']}` `FLIP`)",
            "",
            f"| Prompt ID | Domain | Outcome | Pred Tokens (`A -> B`) | First Diff Char | `{a_id}` Grader | `{b_id}` Grader |",
            "|---|---|---|---:|---:|---|---|",
            *rows,
            "",
        ])
    return "\n".join(lines)


def main() -> int:
    paper_path = EVIDENCE / "paper-bench.json"
    step5_path = EVIDENCE / "step5-cuda-check.json"
    if not paper_path.exists():
        print(f"Waiting for {paper_path} (Phase 2 not yet ingested).")
        return 1
    paper = json.loads(paper_path.read_text(encoding="utf-8"))
    step5 = json.loads(step5_path.read_text(encoding="utf-8"))
    summary = compute_summary(paper, step5, root=ROOT)
    (EVIDENCE / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for name, svg_text in render_all_svgs(summary).items():
        (CHARTS / name).write_text(svg_text, encoding="utf-8")
    (EVIDENCE / "PARITY-DIFFS.md").write_text(render_parity_diffs_md(paper), encoding="utf-8")
    print("BUILT summary_metrics.json, evidence/PARITY-DIFFS.md, and 3 SVG charts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
