#!/usr/bin/env python3
"""
One-command verification & clean-folder reproduction entrypoint.
1. Verifies PLAN.sha256, PLAN-ADDENDUM-MULTI-HW.sha256, patch SHA-256, prompts_50.json SHA-256,
   independent raw-record recomputation, every README table cell, and all 3 SVG chart geometries (check_claims.py).
2. Verifies benchmark runner prompt integrity, pure graders & hardened Docker sandbox flags (scripts/run_benchmark.py --self-test).
3. Verifies zero privacy/internal-path leaks (scripts/privacy_scrub_check.py).
4. Optional `--check-patch <llama_cpp_dir>` tests `git apply --check patches/flat-kv-pool-b13526.patch` on pinned base d2413ce.
5. Optional `--run-bench --server <llama-server> --model <model.gguf> ...` runs the live end-to-end
   long-context speed/needle (Part A) and 50-prompt public quality (Part B) reproduction suite,
   forwarding all MoE-cache, pool, KV-type, DFlash-2 draft, thread, and context settings.
"""
import argparse, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent


def run(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Flat KV Pool evidence, claims, patch integrity, and optionally run live end-to-end benchmarks.")
    ap.add_argument("--check-patch", type=str, default=None, help="Path to clean llama.cpp checkout at commit d2413ce to verify git apply --check")
    ap.add_argument("--run-bench", action="store_true", help="Run live end-to-end Part A (+ optional --part-b) benchmark against a built llama-server")
    ap.add_argument("--server", type=str, default=None, help="Path to built llama-server binary (with --run-bench)")
    ap.add_argument("--model", type=str, default=None, help="Path to Qwen4-35B-A3B / QSA GGUF (with --run-bench)")
    ap.add_argument("--draft-model", type=str, default=None, help="Optional DFlash-2 draft GGUF (with --run-bench)")
    ap.add_argument("--draft-ctk", type=str, default="q8_0", help="Draft model KV K type (default: q8_0)")
    ap.add_argument("--draft-ctv", type=str, default="q4_0", help="Draft model KV V type (default: q4_0)")
    ap.add_argument("--draft-n-max", type=int, default=2, help="DFlash-2 --spec-draft-n-max (default: 2)")
    ap.add_argument("--draft-n-ubatch", type=int, default=32, help="DFlash-2 --spec-draft-n-ubatch (default: 32)")
    ap.add_argument("--chat-template-file", type=str, default=None, help="Optional Jinja chat template file")
    ap.add_argument("--ctx", type=int, default=131072, help="Context size for --run-bench (default: 131072)")
    ap.add_argument("--pool-mib", type=str, default="auto", help="Flat KV pool size for flat arm: integer MiB or 'auto' (default: auto)")
    ap.add_argument("--moe-stock", type=int, default=0, help="--moe-cache-mib for stock arm (default: 0; e.g. 1920 for 128K RTX 3080)")
    ap.add_argument("--moe-flat", type=int, default=0, help="--moe-cache-mib for flat arm (default: 0; e.g. 2560 for 128K RTX 3080 reinvest)")
    ap.add_argument("--ctk", type=str, default="q8_0", help="KV K type (default: q8_0)")
    ap.add_argument("--ctv", type=str, default="q4_0", help="KV V type (default: q4_0)")
    ap.add_argument("--threads", type=int, default=4, help="Decode CPU threads -t (default: 4)")
    ap.add_argument("--threads-batch", type=int, default=8, help="Batch CPU threads -tb (default: 8)")
    ap.add_argument("--ubatch", type=int, default=512, help="Micro-batch size -ub (default: 512)")
    ap.add_argument("--target-chars", type=int, default=430000, help="Approx prompt chars for Part A (~430000 for 128K, ~775000 for 256K)")
    ap.add_argument("--repeats", type=int, default=1, help="Part A repeats for --run-bench (default: 1)")
    ap.add_argument("--part-b", action="store_true", help="Include 50-prompt public quality suite (with --run-bench)")
    ap.add_argument("--humaneval-sandbox", choices=["docker", "skip"], default="docker", help="HumanEval sandbox mode for --part-b: 'docker' (isolated container, default) or 'skip'")
    ap.add_argument("--docker-image", type=str, default="python:3.12-slim", help="Docker image for HumanEval sandbox")
    ap.add_argument("--logs-dir", type=str, default=None, help="Optional directory to write llama-server logs (with --run-bench)")
    ap.add_argument("--port", type=int, default=18468, help="Localhost port for llama-server (default: 18468)")
    ap.add_argument("--out", type=str, default="repro_result.json", help="Output JSON for --run-bench")
    args = ap.parse_args()

    run([sys.executable, "-B", str(ROOT / "check_claims.py")], cwd=ROOT)
    run([sys.executable, "-B", str(ROOT / "scripts" / "run_benchmark.py"), "--self-test"], cwd=ROOT)
    run([sys.executable, "-B", str(ROOT / "scripts" / "privacy_scrub_check.py"), str(ROOT)], cwd=ROOT)

    if args.check_patch:
        patch = ROOT / "patches" / "flat-kv-pool-b13526.patch"
        run(["git", "-C", args.check_patch, "apply", "--check", str(patch)])
        print("PATCH APPLY CHECK PASS on", args.check_patch)

    if args.run_bench:
        if not args.server or not args.model:
            ap.error("--run-bench requires --server and --model")
        cmd = [
            sys.executable, "-B", str(ROOT / "scripts" / "run_benchmark.py"),
            "--server", args.server,
            "--model", args.model,
            "--ctx", str(args.ctx),
            "--pool-mib", str(args.pool_mib),
            "--moe-stock", str(args.moe_stock),
            "--moe-flat", str(args.moe_flat),
            "--ctk", args.ctk,
            "--ctv", args.ctv,
            "--threads", str(args.threads),
            "--threads-batch", str(args.threads_batch),
            "--ubatch", str(args.ubatch),
            "--target-chars", str(args.target_chars),
            "--repeats", str(args.repeats),
            "--port", str(args.port),
            "--out", args.out,
        ]
        if args.chat_template_file:
            cmd += ["--chat-template-file", args.chat_template_file]
        if args.draft_model:
            cmd += [
                "--draft-model", args.draft_model,
                "--draft-ctk", args.draft_ctk,
                "--draft-ctv", args.draft_ctv,
                "--draft-n-max", str(args.draft_n_max),
                "--draft-n-ubatch", str(args.draft_n_ubatch),
            ]
        if args.part_b:
            cmd += ["--part-b", "--humaneval-sandbox", args.humaneval_sandbox, "--docker-image", args.docker_image]
        if args.logs_dir:
            cmd += ["--logs-dir", args.logs_dir]
        run(cmd, cwd=ROOT)

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
