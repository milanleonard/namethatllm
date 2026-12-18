"""Minimal Vast.ai instance controller (reads API key strictly from secret file, never prints it)."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

KEY_FILE = Path(os.environ.get("VAST_API_KEY_FILE", str(Path.home() / ".config/vastai/vast_api_key")))


def _api(method: str, path: str, body=None):
    key = KEY_FILE.read_text().strip()
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json", "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"https://console.vast.ai/api/v0{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw.strip() else {}


def get_instance(inst_id: int) -> dict:
    d = _api("GET", f"/instances/{inst_id}/")
    inst = d.get("instances", d)
    if isinstance(inst, list):
        return inst[0] if inst else {}
    return inst


def show_status(inst_id: int = 0) -> None:
    me = _api("GET", "/users/current/")
    print(f"Credit: ${me.get('credit', 0):.2f} | Balance: ${me.get('balance', 0):.2f}")
    if inst_id > 0:
        x = get_instance(inst_id)
        ssh_host = x.get("ssh_host") or x.get("public_ipaddr")
        ssh_port = x.get("ssh_port")
        print(
            f"  id={x.get('id')} label={x.get('label')} gpu={x.get('gpu_name')} "
            f"status={x.get('actual_status')} ${x.get('dph_total',0):.3f}/hr "
            f"ssh=root@{ssh_host}:{ssh_port} msg={str(x.get('status_msg',''))[:80]}"
        )


def wait_ssh(inst_id: int, timeout_s: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        x = get_instance(inst_id)
        st = x.get("actual_status")
        ssh_host = x.get("ssh_host")
        ssh_port = x.get("ssh_port")
        if st == "running" and ssh_host and ssh_port:
            print(f"READY id={inst_id} ssh_host={ssh_host} ssh_port={ssh_port}", flush=True)
            return
        print(f"  waiting ({int(time.time()-t0)}s): status={st} msg={str(x.get('status_msg',''))[:80]}", flush=True)
        time.sleep(8)
    raise TimeoutError(f"Instance {inst_id} not ready after {timeout_s}s")


def destroy_instance(inst_id: int) -> None:
    res = _api("DELETE", f"/instances/{inst_id}/")
    print(f"Destroyed {inst_id}: {res}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "wait", "destroy"])
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    if args.cmd == "status":
        show_status(args.id)
    elif args.cmd == "wait":
        wait_ssh(args.id, args.timeout)
    elif args.cmd == "destroy":
        destroy_instance(args.id)


if __name__ == "__main__":
    main()
