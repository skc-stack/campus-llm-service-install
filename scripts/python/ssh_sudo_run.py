#!/usr/bin/env python3
"""ssh_sudo_run.py — 自動注入 sudo 密碼"""
import sys
import io
import paramiko

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

def main():
    if len(sys.argv) < 5:
        print("Usage: ssh_sudo_run.py <host> <user> <password> <command...>", file=sys.stderr)
        sys.exit(2)
    host = sys.argv[1]
    user = sys.argv[2]
    pw = sys.argv[3]
    raw_cmd = " ".join(sys.argv[4:])
    # 用 sudo -S 從 stdin 讀密碼；先餵密碼再餵換行避免吞提示
    cmd = f"sudo -S -p '' bash -c {repr(raw_cmd)} 2>/dev/null"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(host, username=user, password=pw, timeout=30, banner_timeout=30)
    except Exception as e:
        print(f"[SSH FAIL] {e}", file=sys.stderr)
        sys.exit(255)

    try:
        stdin, stdout, stderr = client.exec_command(cmd, timeout=900)
        stdin.write(pw + "\n")
        stdin.flush()
        stdin.channel.shutdown_write()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        exit_code = stdout.channel.recv_exit_status()
        if out:
            sys.stdout.write(out)
            if not out.endswith("\n"):
                sys.stdout.write("\n")
        if err:
            sys.stderr.write(f"[stderr]\n{err}")
        sys.stderr.write(f"[exit_code={exit_code}]\n")
        sys.exit(exit_code)
    finally:
        client.close()

if __name__ == "__main__":
    main()
