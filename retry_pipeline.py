#!/usr/bin/env python3
import subprocess
import time
import sys
import urllib.request

def check(url: str, label: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=5)
        print(f"  {label}: ok", flush=True)
        return True
    except Exception as exc:
        print(f"  {label}: FAILED ({exc})", file=sys.stderr, flush=True)
        return False

if not check("http://localhost:8100/warehouses", "ERP"):
    sys.exit(1)
if not check("http://localhost:11434/api/version", "Ollama"):
    sys.exit(1)

STEPS = [
    "make index",
    "make eval-extraction",
    "make eval-all",
    "sync",
    "shutdown -h +2",
]
MAX_RETRIES = 100
RETRY_DELAY = 10

start = 0
for attempt in range(1, MAX_RETRIES + 1):
    print(f"=== Attempt {attempt}/{MAX_RETRIES} ===", flush=True)

    for i in range(start, len(STEPS)):
        step = STEPS[i]
        print(f"[{i+1}/{len(STEPS)}] {step}", flush=True)
        try:
            result = subprocess.run(step, shell=True, timeout=7200)
        except subprocess.TimeoutExpired:
            print(f"Step '{step}' timed out.", flush=True)
            start = i
            break
    else:
        print("All steps completed successfully!", flush=True)
        sys.exit(0)

    if attempt < MAX_RETRIES:
        print(f"Retrying in {RETRY_DELAY}s from step {start+1}...", flush=True)
        time.sleep(RETRY_DELAY)

print("All retries exhausted.", file=sys.stderr)
sys.exit(1)   
