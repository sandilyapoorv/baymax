# Fedora Linux System & User-Space Playbook (Calibrated: Fedora 45)

## Verified Host Profile
- **OS / Kernel:** Fedora release 45 (`7.3.8-300.fc45.x86_64`), Wayland/KDE desktop.
- **CPU / RAM / Disk:** 12 logical CPUs (`4P+4E`), `15 GiB` RAM, `/home` has ~`149 GiB` free.
- **Available tools:** `git`, `gh`, `uv`, `node` (`v22.24.0`), `npm`, `pnpm`, `podman` (`6.2.1`), `gcc`, `make`, `curl`, `wget`, `unzip`, `tar`, `bwrap`, `adb`.
- **No passwordless root:** never block on `sudo dnf install ...` when a user-space install works.

## Local-First Install Hierarchy (Zero Root Needed)
1. **Python tools / CLIs:** `uv tool install <pkg>` or `uv venv` + `uv pip install` (use `--python 3.12` if wheels lack Python `3.15` support).
2. **Node CLIs:** `npx <pkg>` / `pnpm dlx <pkg>` or local project `pnpm add -D <pkg>`.
3. **Standalone binaries / SDK tarballs:** download to `/tmp/<name>.{tar.gz,zip}`, extract to `~/.local/opt/<name>`, symlink binary into `~/.local/bin/<name>`, verify with `which <name> && <name> --version`.
4. **Containers:** `podman` (rootless) instead of `docker`.
5. **Only escalate to user** when a package genuinely requires root (`dnf`, kernel modules, `/etc` system config, udev rules, hardware drivers).

## Safe Diagnostics Rules
- **Installed app versions:** use `rpm -q <pkg>`, `flatpak info <id>`, or desktop file inspection — **NEVER** launch GUI apps with `--version` (some spawn windows or hang!).
- **Memory & background processes:**
  ```bash
  free -h; ps -eo pid,comm,%mem,rss --sort=-rss | head -n 15
  ```
- **User services:** `systemctl --user status <unit>`, `journalctl --user -u <unit> -n 40 --no-pager`.
- **Hardware specs:** trust `lsblk`/`lscpu`/`/sys/class/power_supply` for internal state; verify external physical chassis ports/display specs via `web_research` instead of guessing from `lspci`/`lsusb`.
- **Destructive safety:** never run `rm -rf` outside a scoped target path, overwrite system files in `/etc`/`/usr`, or kill unrelated user desktop processes without explicit confirmation.
