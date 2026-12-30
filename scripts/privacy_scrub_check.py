#!/usr/bin/env python3
"""
Generic public-hygiene scanner for release directories.
Flags accidental local user paths, private network IPs, personal email addresses,
API key prefixes, and PEM private keys across every file in the target folder.
"""
import pathlib, re, sys

FORBIDDEN_PATTERNS = [
    ("windows_user_path", re.compile(r"\b[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+", re.I)),
    ("posix_home_path", re.compile(r"(?<![A-Za-z0-9._-])/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|icloud|proton)\.[a-z]{2,}", re.I)),
    ("private_or_tailscale_ip", re.compile(r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")),
    ("secret_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def scan(root: pathlib.Path) -> list[tuple[str, int, str, str]]:
    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".gz", ".bin", ".exe"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        rel = p.relative_to(root).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in FORBIDDEN_PATTERNS:
                m = rx.search(line)
                if m:
                    findings.append((rel, lineno, label, m.group(0)))
    return findings


def main() -> int:
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent
    findings = scan(root)
    if findings:
        print(f"PRIVACY HYGIENE FAILED: {len(findings)} hit(s) in {root}:")
        for rel, ln, label, match in findings[:50]:
            print(f"  {rel}:{ln} [{label}] -> {match!r}")
        return 1
    print(f"PRIVACY HYGIENE PASS: 0 forbidden hits across {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
