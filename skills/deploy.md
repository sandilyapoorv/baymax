# Deployment & Hosting Playbook (Calibrated: Fedora 45)

## Verified Local Toolchain
- **Containers:** **`podman 6.2.1`** (`docker` is NOT installed — use `podman` or rootless `podman-compose` syntax).
- **Git / GitHub:** `git`, **`gh`** (GitHub CLI).
- **Cloud CLIs:** `vercel` and `wrangler` are not installed globally — invoke on demand via `npx vercel` / `npx wrangler` (or `pnpm dlx`), never `sudo npm i -g`.
- **Services:** `systemd --user` for local daemons; `bwrap` available for sandboxed checks.

## Pre-Deploy Checklist (Never Skip)
1. Build passes locally from clean state (`npm run build`, `pytest`, `./gradlew assembleDebug`, etc.).
2. Secrets audit: confirm `.env`, API keys, tokens, and private keys are gitignored and NOT hardcoded in tracked files.
3. Runtime config: bind servers to `0.0.0.0` (container) or `127.0.0.1` (local behind reverse proxy), read `PORT` from env, expose `/health` or equivalent liveness route.
4. Confirm exact rollback path before mutating a live service (previous container tag, git commit SHA, or backup config).

## Target Recipes
- **Rootless Container (Podman):**
  ```bash
  podman build -t <app>:<tag> .
  podman run --rm -p 127.0.0.1:8080:8080 --name <app>-smoke <app>:<tag>
  curl -fsS http://127.0.0.1:8080/health
  podman stop <app>-smoke
  ```
- **Local Background Daemon (`systemd --user`):** write unit in `~/.config/systemd/user/<name>.service` with absolute paths, `Restart=on-failure`, then `systemctl --user daemon-reload && systemctl --user enable --now <name>.service` and verify via `systemctl --user status <name>` + `journalctl --user -u <name> -n 30`.
- **Static Site / Edge (GitHub Pages / Cloudflare Pages / Vercel):** build locally first, verify `dist/` exists and `index.html` loads relative assets, then run `npx wrangler pages deploy dist` or `npx vercel` (ask user **only** for login/auth token if CLI isn't signed in).

## Safety Rules
- Never run `git push --force`, delete prod volumes/databases, open public firewall ports, or rotate live secrets without explicit user approval.
- After deployment, verify the real URL/port with `curl -fsS -I` and check logs for startup errors before declaring done.
