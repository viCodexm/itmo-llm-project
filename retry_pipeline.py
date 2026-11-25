#!/usr/bin/env python3
import subprocess
import time
import sys

STEPS = [
    "make index",
    "make eval-extraction",
    "make eval-all",
    "shutdown now",
]
MAX_RETRIES = 100
RETRY_DELAY = 10

start = 0
for attempt in range(1, MAX_RETRIES + 1):
    print(f"=== Attempt {attempt}/{MAX_RETRIES} ===", flush=True)

    for i in range(start, len(STEPS)):
        step = STEPS[i]
        print(f"[{i+1}/{len(STEPS)}] {step}", flush=True)
        result = subprocess.run(step, shell=True)

        if result.returncode != 0:
            print(f"Step '{step}' failed (exit {result.returncode}).", flush=True)
            start = i  # resume from this step next time
            break
    else:
        print("All steps completed successfully!", flush=True)
        sys.exit(0)

    if attempt < MAX_RETRIES:
        print(f"Retrying in {RETRY_DELAY}s from step {start+1}...", flush=True)
        time.sleep(RETRY_DELAY)

print("All retries exhausted.", file=sys.stderr)
sys.exit(1)   
