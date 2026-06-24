#!/usr/bin/env python3
"""check_dgx_example.py - example: probe N DGX Spark nodes for vLLM health

This is a sanitized example showing how to drive `paramiko` against a
fleet of DGX nodes from a single admin workstation. Adapt HOSTS to your
own LAN.

Usage:
    export DGX_PASSWORD='...'
    python check_dgx_example.py

Dependencies:
    pip install paramiko
"""
import os
import sys
import io
import paramiko

# Force UTF-8 on Windows to avoid cp950 decoding errors
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# === Configuration: edit these for your cluster ===
PASSWORD = os.environ.get("DGX_PASSWORD")
if not PASSWORD:
    sys.exit("Set DGX_PASSWORD in the environment first (do not hardcode it).")

USER = "kghs"  # SSH user on the DGX nodes

# Add one entry per DGX. Example uses RFC 1918 placeholders.
HOSTS = [
    ("10.0.0.1", "DGX #1"),
    ("10.0.0.2", "DGX #2"),
    # ("10.0.0.3", "DGX #3"),
]


def run(client, cmd, timeout=15):
    """Run a non-sudo command. Returns (rc, stdout, stderr)."""
    sin, so, se = client.exec_command(cmd, timeout=timeout)
    out = so.read().decode("utf-8", errors="replace")
    err = se.read().decode("utf-8", errors="replace")
    return so.channel.recv_exit_status(), out.strip(), err.strip()


def run_sudo(client, cmd, timeout=15):
    """Run a sudo command, auto-feeding the password."""
    full = f"sudo -S -p '' {cmd}"
    sin, so, se = client.exec_command(full, timeout=timeout)
    sin.write(PASSWORD + "\n")
    sin.flush()
    sin.channel.shutdown_write()
    out = so.read().decode("utf-8", errors="replace")
    err = se.read().decode("utf-8", errors="replace")
    return so.channel.recv_exit_status(), out.strip(), err.strip()


def check_host(host, label):
    print(f"\n{'=' * 64}\n{label}  {host}\n{'=' * 64}")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        c.connect(host, username=USER, password=PASSWORD,
                  timeout=10, banner_timeout=10,
                  allow_agent=False, look_for_keys=False)
    except Exception as e:
        print(f"[SSH FAIL] {e}")
        return

    try:
        # systemd
        rc, out, _ = run(c, "systemctl is-active qwen36")
        sym = "[OK]" if out == "active" else "[FAIL]"
        print(f"[svc]    {sym} qwen36 systemd = {out}")

        # port 8000
        rc, out, _ = run_sudo(c, "ss -tlnp 2>/dev/null | grep ':8000 '")
        if out:
            print(f"[port]   [OK] port 8000 LISTEN -- {out}")
        else:
            print(f"[port]   [FAIL] port 8000 NOT listening")

        # GPU
        rc, out, _ = run(c,
                         "nvidia-smi --query-gpu=index,utilization.gpu,"
                         "temperature.gpu,power.draw --format=csv,noheader")
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                idx, util, temp, pwr = parts[:4]
                print(f"[gpu]    GPU{idx}: util={util}  temp={temp}  power={pwr}")

        # firewall: confirm LB subnet is allowed
        rc, out, _ = run_sudo(c, "ufw status | grep -E '8000'")
        print(f"[ufw]    {out}")

        # recent errors
        rc, out, _ = run_sudo(c,
                              "journalctl -u qwen36 -n 200 --no-pager 2>/dev/null "
                              "| grep -iE 'error|fail|kill|oom|traceback|exception' "
                              "| grep -v 'systemd-coredump' | tail -5")
        if out:
            print(f"[journal] [WARN] recent errors:")
            for line in out.splitlines():
                print(f"          {line[:200]}")
        else:
            print(f"[journal] [OK] no errors in last 200 lines")
    finally:
        c.close()


def main():
    for host, label in HOSTS:
        check_host(host, label)


if __name__ == "__main__":
    main()