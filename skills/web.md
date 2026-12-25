# Web & Frontend Playbook (Calibrated: Fedora 45)

## Verified Local Toolchain
- **Node:** `v22.24.0` (`~/.local/bin/node`), `npm`, `npx`, `pnpm`, `corepack`. (`bun` is missing.)
- **Python:** `3.15.2` (system), `3.12` (`~/.local/bin/python3.12`), **`uv`** (`~/.local/bin/uv`). Use `uv` or `.venv/` instead of global `pip3`.

## Stack Selection
- **Static / simple landing page:** vanilla HTML + CSS + ES modules (zero build overhead, instant preview).
- **Interactive SPA / dashboard:** Vite + React + TypeScript via `pnpm create vite` (fast, tiny `node_modules`).
- **Full-stack / SSR / SEO:** Next.js or FastAPI/Starlette + Vite frontend.
- Keep dependencies minimal; prefer native CSS variables, flex/grid, and modern `<dialog>` / Fetch API over bloated UI kits unless requested.

## Design & Quality Invariants
- Clean typography scale, consistent spacing grid (4/8 px), strong contrast (`>= 4.5:1`), clear visual hierarchy, dark/light polish where appropriate.
- Responsive across mobile (`390px`) and desktop (`1280px+`) — avoid fixed widths that overflow horizontally.
- Semantic HTML (`header`, `main`, `nav`, `button`, accessible `label`/`aria-label`), real loading/empty/error states, zero dead buttons or fake placeholder data.
- Keep secrets/API keys out of client bundles (use `.env.local` + server proxy).

## Implementation Flow
1. Check existing files (`package.json`, `vite.config.*`, `tsconfig.json`, `index.html`) before scaffolding.
2. Install packages locally with `pnpm install` (or `npm install`) — never `sudo npm install -g`.
3. Separate layout/theme tokens (`src/styles.css` or `index.css`), data/state (`src/data/` or `src/api/`), and focused UI components (`src/components/`).
4. Wire real interactions (forms, filters, persistence in `localStorage` or backend API) with zero console errors or `TODO` stubs.

## Build & Verification Gate
```bash
pnpm run build        # or: npm run build
npx tsc --noEmit      # when TypeScript is present
```
- Optional smoke check for built output: serve briefly (`python3 -m http.server 0` or `pnpm preview --port 4173`) and confirm HTTP `200`, non-empty HTML, and zero missing local assets; always stop any temporary server after checking.
- Report exact output directory (`dist/`, `build/`, `.next/`), bundle check exit code, and any unverified browser/visual detail honestly.
