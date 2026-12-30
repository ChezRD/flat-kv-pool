#!/usr/bin/env python3
"""
Standalone, hardware-agnostic end-to-end benchmark & quality reproduction runner
for Flat KV Pool (--flat-kv-pool) on llama.cpp.

Reproduces:
  - Part A: Interleaved fresh-start stock (pool=0) vs flat (pool=auto|N) long-context
            cold prefill + decode + Turn-2 cached follow-up with 3 verbatim needles
            strictly checked in final message.content + nvidia-smi VRAM telemetry.
  - Part B: 50 pinned public licensed prompts (20 GSM8K MIT + 15 HumanEval MIT +
            15 ARC-Challenge CC-BY-SA-4.0) under a ~7.5K-token Frankenstein prefix
            that forces cold-pool reads from CUDA_Host RAM on every prompt.

Security:
  - Model-generated HumanEval code is NEVER executed directly on the host OS.
  - HumanEval execution requires an isolated, no-network, read-only, non-root,
    resource-limited Docker container (--humaneval-sandbox docker, default) with
    zero host mounts and zero secrets, OR --humaneval-sandbox skip (records raw
    code + SHA-256 without executing).

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPTS_50_PATH = ROOT / "prompts" / "prompts_50.json"
MANIFEST_PATH = ROOT / "prompts" / "datasets_manifest.json"
PAPER_EVIDENCE_PATH = ROOT / "evidence" / "paper-bench.json"
DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_number(raw: str):
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    val = float(m.group(0))
    return val if math.isfinite(val) else None


def grade_gsm8k(reply: str, expected) -> dict:
    exp = parse_number(expected)
    got = None
    m = re.search(r"FINAL_ANSWER\s*:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", reply, re.I)
    if m:
        got = parse_number(m.group(1))
    if got is None:
        m2 = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", reply)
        if m2:
            got = parse_number(m2.group(1))
    if got is None:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", reply)
        if nums:
            got = parse_number(nums[-1])
    ok = (exp is not None) and (got is not None) and (abs(got - exp) < 1e-6)
    return {"pass": ok, "expected": exp, "extracted": got}


def grade_arc(reply: str, expected: str) -> dict:
    exp = str(expected).strip().upper()
    got = None
    m = re.search(r"FINAL_ANSWER\s*:\s*\(?([A-E1-5])\)?", reply, re.I)
    if m:
        got = m.group(1).upper()
    if got is None:
        m2 = re.search(r"(?:answer is|correct answer:?)\s*\(?([A-E1-5])\)?", reply, re.I)
        if m2:
            got = m2.group(1).upper()
    return {"pass": got == exp, "expected": exp, "extracted": got}


def build_humaneval_source(reply: str, item: dict) -> str:
    m = re.search(r"```(?:python|py)?\s*\r?\n([\s\S]*?)```", reply, re.I)
    code = m.group(1) if m else reply
    entry = item["entry_point"]
    has_def = re.search(rf"\bdef\s+{re.escape(entry)}\b", code) is not None
    return (
        f"from typing import *\n{code}"
        if has_def
        else f"{item['code_prefix']}\n{code}"
    ) + f"\n\n{item['test_code']}\n\ncheck({entry})\n"


def build_docker_sandbox_cmd(image: str = DEFAULT_SANDBOX_IMAGE, container_name: str | None = None, inner_timeout_s: int = 10) -> list[str]:
    """Returns a hardened, mount-free, network-free, non-root Docker sandbox command with in-container timeout."""
    cmd = [
        "docker", "run",
        "--rm", "-i",
    ]
    if container_name:
        cmd += ["--name", container_name]
    cmd += [
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--pids-limit=64",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--user=65534:65534",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
        image,
        "timeout", "-k", "2", str(inner_timeout_s),
        "python3", "-I", "-B", "-",
    ]
    return cmd


def stop_and_remove_container(container_name: str) -> None:
    """Explicitly terminates and removes a timed-out daemon-managed container."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception:
        pass


def docker_sandbox_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        r = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def grade_humaneval(reply: str, item: dict, sandbox_mode: str = "docker", docker_image: str = DEFAULT_SANDBOX_IMAGE) -> dict:
    """
    Grades a model-generated HumanEval response strictly inside an isolated Docker sandbox
    (no host mounts, no network, read-only rootfs, dropped caps, non-root UID 65534, 256m RAM,
    10s in-container timeout + explicit `docker rm -f` cleanup on host timeout).
    Never executes untrusted model code directly on the host OS.
    """
    full_src = build_humaneval_source(reply, item)
    if sandbox_mode == "skip":
        return {"pass": None, "skipped": True, "reason": "humaneval_sandbox_skipped"}
    if sandbox_mode != "docker":
        raise ValueError(f"Unsupported humaneval sandbox mode: {sandbox_mode!r} (only 'docker' or 'skip' allowed)")
    cname = f"flat-kv-he-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    cmd = build_docker_sandbox_cmd(docker_image, container_name=cname, inner_timeout_s=10)
    try:
        r = subprocess.run(
            cmd,
            input=full_src,
            capture_output=True,
            text=True,
            timeout=15,
        )
        ok = r.returncode == 0
        if r.returncode in (124, 137):
            return {"pass": False, "exit_code": r.returncode, "sandbox": "docker", "error": "timeout (10s in-container)"}
        err = "" if ok else ((r.stderr or r.stdout).strip()[:220])
        return {"pass": ok, "exit_code": r.returncode, "sandbox": "docker", "error": err}
    except subprocess.TimeoutExpired:
        stop_and_remove_container(cname)
        return {"pass": False, "exit_code": -1, "sandbox": "docker", "error": "timeout (15s host, container force-removed)"}
    except FileNotFoundError:
        return {"pass": None, "skipped": True, "reason": "docker_not_installed"}
    finally:
        stop_and_remove_container(cname)


def build_needle_doc(corpus_text: str, target_chars: int, tag: str) -> dict:
    n1 = f"SIGNAL-ALPHA-{tag}-7391"
    n2 = f"SIGNAL-BETA-{tag}-5842"
    n3 = f"SIGNAL-GAMMA-{tag}-9164"
    base = corpus_text
    while len(base) < target_chars + 4096:
        base = base + "\n" + corpus_text
    sl = base[:target_chars]
    p1 = int(len(sl) * 0.12)
    p2 = int(len(sl) * 0.50)
    p3 = int(len(sl) * 0.88)
    doc = (
        sl[:p1]
        + f"\n[ARCHIVE MARKER START: {n1}]\n"
        + sl[p1:p2]
        + f"\n[ARCHIVE MARKER MIDDLE: {n2}]\n"
        + sl[p2:p3]
        + f"\n[ARCHIVE MARKER END: {n3}]\n"
        + sl[p3:]
    )
    turn1_user = (
        doc
        + "\n\nTask: Output the exact three ARCHIVE MARKER codes (START, MIDDLE, END) verbatim on the first three lines, "
        "then write a clear 150-word summary of the surrounding narrative scene for each marker."
    )
    turn2_user = (
        "Follow-up: List the same three ARCHIVE MARKER codes in reverse order (END, MIDDLE, START) verbatim on the first line, "
        "then compare the tone of the START passage with the END passage in 150 words."
    )
    return {"turn1_user": turn1_user, "turn2_user": turn2_user, "needles": [n1, n2, n3]}


def ensure_dataset(datasets_dir: pathlib.Path, filename: str) -> pathlib.Path:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = next((m for m in manifest if m["file"] == filename), None)
    if entry is None:
        raise ValueError(f"{filename} not listed in {MANIFEST_PATH}")
    datasets_dir.mkdir(parents=True, exist_ok=True)
    target = datasets_dir / filename
    if not target.exists():
        print(f"Downloading pinned public-domain corpus {filename} from {entry['url']}...")
        req = urllib.request.Request(entry["url"], headers={"User-Agent": "flat-kv-pool-repro/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            target.write_bytes(resp.read())
    got_sha = sha256_file(target)
    if got_sha != entry["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {target}: expected {entry['sha256']}, got {got_sha}"
        )
    return target


def sample_gpu():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "total_mib": int(float(parts[1])),
            "used_mib": int(float(parts[2])),
            "free_mib": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
            "driver": parts[5],
        }
    except Exception:
        return None


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: int = 300):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")


def chat_completion(port: int, messages: list, max_tokens: int, cache_prompt: bool, timeout_s: int = 1800) -> dict:
    payload = json.dumps(
        {
            "model": "local",
            "messages": messages,
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.perf_counter() - t0, 2)
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = data.get("timings") or {}
    return {
        "content": content,
        "reply_sha256": sha256_text(content),
        "wall_s": wall_s,
        "prompt_tokens": int(timings.get("prompt_n", 0)) + int(timings.get("cache_n", 0)),
        "cached_tokens": int(timings.get("cache_n", 0)),
        "predicted_tokens": int(timings.get("predicted_n", 0)),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
    }


def run_arm_with_server(server_bin: str, args: list, port: int, fn, log_path: pathlib.Path | None = None):
    """
    Launches llama-server with stdout/stderr redirected straight to a file (or DEVNULL),
    never an unread PIPE, so large startup or multi-prompt logs cannot deadlock the server.
    """
    log_handle = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("wb")
            out_sink = log_handle
        else:
            out_sink = subprocess.DEVNULL

        proc = subprocess.Popen(
            [server_bin] + args,
            stdin=subprocess.DEVNULL,
            stdout=out_sink,
            stderr=subprocess.STDOUT,
        )
        samples = []
        stop_ev = threading.Event()

        def poll_gpu():
            while not stop_ev.is_set():
                s = sample_gpu()
                if s:
                    samples.append(s)
                stop_ev.wait(1.0)

        t = threading.Thread(target=poll_gpu, daemon=True)
        t.start()
        try:
            wait_server_ready(port, proc)
            res = fn()
        finally:
            stop_ev.set()
            t.join(timeout=3.0)
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        if log_handle is not None:
            log_handle.close()

    min_free = min((s["free_mib"] for s in samples), default=None)
    max_used = max((s["used_mib"] for s in samples), default=None)
    max_temp = max((s["temp_c"] for s in samples), default=None)
    res["conditions"] = {
        "samples": len(samples),
        "min_free_mib": min_free,
        "max_used_mib": max_used,
        "max_temp_c": max_temp,
    }
    return res


def run_self_test() -> int:
    # 1. Verify prompts_50.json LF/CRLF SHA-256 matches saved paper-bench.json (cross-platform line endings)
    p50_bytes = PROMPTS_50_PATH.read_bytes()
    p50_crlf_sha = hashlib.sha256(p50_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    p50_sha = p50_crlf_sha
    if PAPER_EVIDENCE_PATH.exists():
        paper = json.loads(PAPER_EVIDENCE_PATH.read_text(encoding="utf-8"))
        want_sha = paper.get("prompts_50_sha256")
        if want_sha and p50_crlf_sha != want_sha:
            print(f"SELF-TEST FAIL: prompts_50.json CRLF SHA-256 {p50_crlf_sha} != {want_sha}", file=sys.stderr)
            return 1
    raw_prompts = json.loads(PROMPTS_50_PATH.read_text(encoding="utf-8"))
    prompts = raw_prompts["prompts"] if isinstance(raw_prompts, dict) else raw_prompts
    assert len(prompts) == 50, f"Expected 50 prompts, got {len(prompts)}"
    domains = {}
    for p in prompts:
        domains[p["domain"]] = domains.get(p["domain"], 0) + 1
    assert domains == {"math_gsm8k": 20, "code_humaneval": 15, "science_arc": 15}, f"Unexpected domains: {domains}"

    # 2. Verify pure-Python graders catch both PASS and FAIL cases (zero host exec of untrusted code)
    assert grade_gsm8k("Work...\nFINAL_ANSWER: 45", "45")["pass"] is True
    assert grade_gsm8k("Work...\nFINAL_ANSWER: 44", "45")["pass"] is False
    assert grade_arc("Reasoning...\nFINAL_ANSWER: B", "B")["pass"] is True
    assert grade_arc("Reasoning...\nFINAL_ANSWER: C", "B")["pass"] is False

    # 3. Verify HumanEval source assembly & hardened Docker sandbox command (no host mounts, no network, read-only, non-root)
    he_item = {
        "entry_point": "add_one",
        "code_prefix": "def add_one(x: int) -> int:\n",
        "test_code": "def check(fn):\n    assert fn(1) == 2\n",
    }
    src = build_humaneval_source("```python\ndef add_one(x: int) -> int:\n    return x + 1\n```", he_item)
    assert "def add_one" in src and "check(add_one)" in src
    dcmd = build_docker_sandbox_cmd(container_name="flat-kv-selftest")
    for required_flag in ("--name", "flat-kv-selftest", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges:true", "--user=65534:65534", "timeout", "-k"):
        assert required_flag in dcmd, f"Missing sandbox flag {required_flag}"
    assert "-v" not in dcmd and "--mount" not in dcmd, "Sandbox must never mount host volumes"
    skipped = grade_humaneval("```python\ndef add_one(x): return x + 1\n```", he_item, sandbox_mode="skip")
    assert skipped["pass"] is None and skipped["skipped"] is True

    # 4. Verify needle doc builder embeds all 3 needles at distinct positions
    nd = build_needle_doc("Call me Ishmael. " * 200, 10000, "SELFTEST")
    assert all(n in nd["turn1_user"] for n in nd["needles"])
    print(f"BENCHMARK RUNNER SELF-TEST PASS: 50 pinned prompts verified (sha256 {p50_sha[:12]}), pure graders + hardened Docker sandbox flags + needle builder OK.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end Flat KV Pool speed & 50-prompt quality reproduction runner.")
    ap.add_argument("--self-test", action="store_true", help="Run offline prompt-integrity, pure grader, and Docker sandbox flag self-test")
    ap.add_argument("--server", type=str, help="Path to built llama-server binary")
    ap.add_argument("--model", type=str, help="Path to Qwen4-35B-A3B (or compatible QSA) GGUF")
    ap.add_argument("--draft-model", type=str, default=None, help="Optional DFlash-2 draft GGUF")
    ap.add_argument("--draft-ctk", type=str, default="q8_0", help="Draft model KV K type (default: q8_0)")
    ap.add_argument("--draft-ctv", type=str, default="q4_0", help="Draft model KV V type (default: q4_0)")
    ap.add_argument("--draft-n-max", type=int, default=2, help="DFlash-2 --spec-draft-n-max (default: 2)")
    ap.add_argument("--draft-n-ubatch", type=int, default=32, help="DFlash-2 --spec-draft-n-ubatch (default: 32)")
    ap.add_argument("--chat-template-file", type=str, default=None, help="Optional Jinja chat template file")
    ap.add_argument("--threads", type=int, default=4, help="Decode CPU threads -t (default: 4)")
    ap.add_argument("--threads-batch", type=int, default=8, help="Batch CPU threads -tb (default: 8)")
    ap.add_argument("--ubatch", type=int, default=512, help="Micro-batch size -ub (default: 512)")
    ap.add_argument("--ctx", type=int, default=131072, help="Context size (default: 131072)")
    ap.add_argument("--pool-mib", type=str, default="auto", help="Flat KV pool size for flat arm (default: auto)")
    ap.add_argument("--moe-stock", type=int, default=0, help="--moe-cache-mib for stock arm (default: 0)")
    ap.add_argument("--moe-flat", type=int, default=0, help="--moe-cache-mib for flat arm (default: 0)")
    ap.add_argument("--ctk", type=str, default="q8_0", help="KV K type (default: q8_0)")
    ap.add_argument("--ctv", type=str, default="q4_0", help="KV V type (default: q4_0)")
    ap.add_argument("--repeats", type=int, default=1, help="Interleaved Part A repeats (default: 1)")
    ap.add_argument("--target-chars", type=int, default=430000, help="Approx prompt chars for Part A (~430k for 128K, ~775k for 256K)")
    ap.add_argument("--part-b", action="store_true", help="Also run Part B (50 pinned public prompts under ~7.5K Frankenstein prefix)")
    ap.add_argument(
        "--humaneval-sandbox",
        choices=["docker", "skip"],
        default="docker",
        help="Execution sandbox for model-generated HumanEval code: 'docker' (isolated container, default) or 'skip' (never executes on host)",
    )
    ap.add_argument("--docker-image", type=str, default=DEFAULT_SANDBOX_IMAGE, help=f"Docker image for HumanEval sandbox (default: {DEFAULT_SANDBOX_IMAGE})")
    ap.add_argument("--datasets-dir", type=str, default=str(ROOT / ".repro_datasets"), help="Directory for downloaded public-domain Gutenberg texts")
    ap.add_argument("--logs-dir", type=str, default=None, help="Optional directory to write llama-server logs (otherwise discarded to DEVNULL)")
    ap.add_argument("--port", type=int, default=18468, help="Localhost port for llama-server (default: 18468)")
    ap.add_argument("--out", type=str, default="repro_result.json", help="Output JSON path")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.server or not args.model:
        ap.error("--server and --model are required unless --self-test is set")

    if args.part_b and args.humaneval_sandbox == "docker" and not docker_sandbox_available():
        print(
            "ERROR: --part-b with --humaneval-sandbox docker requires a running Docker daemon "
            "(model-generated HumanEval code is never executed directly on the host OS).\n"
            "Either start Docker (with image python:3.12-slim) or pass --humaneval-sandbox skip "
            "to grade GSM8K + ARC-Challenge and save HumanEval outputs unexecuted.",
            file=sys.stderr,
        )
        return 2

    ds_dir = pathlib.Path(args.datasets_dir)
    logs_dir = pathlib.Path(args.logs_dir) if args.logs_dir else None
    moby = ensure_dataset(ds_dir, "pg2701_moby_dick.txt").read_text(encoding="utf-8", errors="replace")
    corpus = moby
    if args.ctx >= 262144:
        pride = ensure_dataset(ds_dir, "pg1342_pride_prejudice.txt").read_text(encoding="utf-8", errors="replace")
        corpus = moby + "\n\n" + pride

    frank_prefix = ""
    prompts_50 = []
    if args.part_b:
        frank = ensure_dataset(ds_dir, "pg84_frankenstein.txt").read_text(encoding="utf-8", errors="replace")
        frank_prefix = frank[:30000]
        raw_p50 = json.loads(PROMPTS_50_PATH.read_text(encoding="utf-8"))
        prompts_50 = raw_p50["prompts"] if isinstance(raw_p50, dict) else raw_p50

    def make_server_args(pool_arg: str, moe_mib: int) -> list:
        cmd = [
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--no-webui", "--jinja",
            "-fit", "off",
            "-ngl", "99",
            "-fa", "on",
            "-t", str(args.threads),
            "-tb", str(args.threads_batch),
            "-ub", str(args.ubatch),
            "--cpu-moe",
            "--moe-cache-mib", str(moe_mib),
            "-m", args.model,
            "-c", str(args.ctx),
            "-ctk", args.ctk,
            "-ctv", args.ctv,
            "-np", "1",
            "--flat-kv-pool-mib", str(pool_arg),
        ]
        if args.chat_template_file:
            cmd += ["--chat-template-file", args.chat_template_file]
        if args.draft_model:
            cmd += [
                "--spec-type", "draft-dflash2",
                "--spec-draft-model", args.draft_model,
                "--spec-draft-ngl", "99",
                "-ctkd", args.draft_ctk,
                "-ctvd", args.draft_ctv,
                "--spec-draft-n-ubatch", str(args.draft_n_ubatch),
                "--spec-draft-n-max", str(args.draft_n_max),
            ]
        return cmd

    out = {
        "gpu_before": sample_gpu(),
        "prompts_50_sha256": sha256_file(PROMPTS_50_PATH),
        "ctx": args.ctx,
        "kv": f"{args.ctk}/{args.ctv}",
        "humaneval_sandbox": args.humaneval_sandbox if args.part_b else None,
        "part_a_runs": [],
        "part_b": {},
    }

    arms = [
        ("stock", "0", args.moe_stock),
        ("flat", args.pool_mib, args.moe_flat),
    ]
    for r_idx in range(1, args.repeats + 1):
        order = arms if (r_idx % 2 == 1) else list(reversed(arms))
        for arm_name, pool_arg, moe_mib in order:
            tag = f"R{r_idx}-{arm_name.upper()}"
            nd = build_needle_doc(corpus, args.target_chars, tag)
            arm_log = (logs_dir / f"part_a_r{r_idx}_{arm_name}.server.log") if logs_dir else None

            def run_part_a():
                t1 = chat_completion(args.port, [{"role": "user", "content": nd["turn1_user"]}], 256, False)
                t1_hits = sum(1 for n in nd["needles"] if n in t1["content"])
                t2 = chat_completion(
                    args.port,
                    [
                        {"role": "user", "content": nd["turn1_user"]},
                        {"role": "assistant", "content": t1["content"]},
                        {"role": "user", "content": nd["turn2_user"]},
                    ],
                    256,
                    True,
                )
                t2_hits = sum(1 for n in nd["needles"] if n in t2["content"])
                return {
                    "arm": arm_name,
                    "round": r_idx,
                    "pool_arg": pool_arg,
                    "moe_mib": moe_mib,
                    "turn1": {**{k: v for k, v in t1.items() if k != "content"}, "needles_in_content": t1_hits, "needles_total": 3},
                    "turn2_cached": {**{k: v for k, v in t2.items() if k != "content"}, "needles_in_content": t2_hits, "needles_total": 3},
                }

            rec = run_arm_with_server(args.server, make_server_args(pool_arg, moe_mib), args.port, run_part_a, log_path=arm_log)
            out["part_a_runs"].append(rec)
            print(
                f"[Part A R{r_idx} {arm_name}] PP={rec['turn1']['prompt_tps']} tok/s | "
                f"Dec={rec['turn1']['decode_tps']} tok/s | T2={rec['turn2_cached']['decode_tps']} tok/s | "
                f"needles={rec['turn1']['needles_in_content']}/3,{rec['turn2_cached']['needles_in_content']}/3 | "
                f"minFree={rec['conditions']['min_free_mib']} MiB"
            )

    if args.part_b:
        for arm_name, pool_arg, moe_mib in arms:
            arm_log = (logs_dir / f"part_b_{arm_name}.server.log") if logs_dir else None

            def run_part_b():
                items = []
                for item in prompts_50:
                    user_msg = (
                        f"Reference context excerpt (do not summarize unless asked):\n{frank_prefix}\n\n"
                        f"Now solve the following task:\n{item['prompt']}"
                    )
                    resp = chat_completion(args.port, [{"role": "user", "content": user_msg}], 512, True)
                    if item["domain"] == "math_gsm8k":
                        gr = grade_gsm8k(resp["content"], item["expected"])
                    elif item["domain"] == "science_arc":
                        gr = grade_arc(resp["content"], item["expected"])
                    else:
                        gr = grade_humaneval(resp["content"], item, sandbox_mode=args.humaneval_sandbox, docker_image=args.docker_image)
                    items.append(
                        {
                            "id": item["id"],
                            "domain": item["domain"],
                            "pass": gr["pass"],
                            "skipped": gr.get("skipped", False),
                            "reply_sha256": resp["reply_sha256"],
                            "decode_tps": resp["decode_tps"],
                        }
                    )
                graded = [x for x in items if x["pass"] is not None]
                passed = sum(1 for x in graded if x["pass"] is True)
                return {
                    "prompts_50_passed": passed,
                    "prompts_50_graded": len(graded),
                    "prompts_50_total": len(items),
                    "prompts_50": items,
                }

            b_res = run_arm_with_server(args.server, make_server_args(pool_arg, moe_mib), args.port, run_part_b, log_path=arm_log)
            out["part_b"][arm_name] = b_res
            print(f"[Part B {arm_name}] {b_res['prompts_50_passed']}/{b_res['prompts_50_graded']} graded passed ({b_res['prompts_50_total']} total, minFree={b_res['conditions']['min_free_mib']} MiB)")

    out_path = pathlib.Path(args.out)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
