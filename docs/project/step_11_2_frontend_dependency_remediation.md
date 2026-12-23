# Step 11.2 — Frontend Dependency Remediation

## Root Cause

`pnpm` (`12.3.4`) defaulted to `isolated` symlinked `node_modules` on Windows, failing with `Access is denied (os error 5)` when creating symlinks inside `Frontend/node_modules/.pnpm` without Windows Developer Mode.

## Remediation Applied

1. Configured `nodeLinker: hoisted` in [Frontend/pnpm-workspace.yaml](file:///d:/Verity%20AI/Frontend/pnpm-workspace.yaml), preserving `Frontend/package.json` and `Frontend/pnpm-lock.yaml`.
2. Executed `cd Frontend; pnpm install --node-linker hoisted --offline --frozen-lockfile` (`+343` packages reused from `D:\.pnpm-store\v11`, `0` downloaded).
3. Verified `Frontend/node_modules/.bin` (`tsc`, `next`, `shadcn`, etc.) and `pnpm exec next --version` (`Next.js v16.4.1`).
4. Removed `typescript: { ignoreBuildErrors: true }` from [Frontend/next.config.mjs](file:///d:/Verity%20AI/Frontend/next.config.mjs).
5. Verified `cd Frontend; pnpm exec tsc --noEmit` (exit `0`) and `cd Frontend; pnpm build` (exit `0`).
