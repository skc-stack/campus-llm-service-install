#!/usr/bin/env python3
"""非互動 SSH 執行器：ssh_run.py <host> <user> <password> <command..."""
import sys
import io
import paramiko

# 強制 UTF-8 輸出避免 Windows cp950 編碼錯誤
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

def main():
    if len(sys.argv) < 5:
        print("Usage: ssh_run.py <host> <user> <password> <command...>", file=sys.stderr)
        sys.exit(2)

    host = sys.argv[1]
    user = sys.argv[2]
    password = sys.argv[3]
    command = " ".join(sys.argv[4:])

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(host, username=user, password=password, timeout=30, banner_timeout=30)
    except Exception as e:
        print(f"[SSH CONNECT FAILED] {e}", file=sys.stderr)
        sys.exit(255)

    try:
        stdin, stdout, stderr = client.exec_command(command, timeout=900)
        # Stream stdout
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
