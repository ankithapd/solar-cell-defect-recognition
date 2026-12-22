# SolarInspect research dashboard update

Extract this archive into the existing solar-cell-defect-recognition project root.
Back up any personal modifications before replacing frontend/src/app/research/page.tsx.
This patch adds frontend/src/lib/research.ts as the dashboard's pure calculation helpers.

Start FastAPI and the Next.js frontend as usual. No new dependencies, backend changes, or retraining are required.

The dashboard reads the existing formal results from the local research API. E1 vs E4 uses the same Poly target; E2 vs E3 uses the same Mono target. The gap is within-type minus cross-type. A metric without stored bootstrap intervals is explicitly marked as unavailable. The chart and tables never create substitute results.

Verified: TypeScript, Next.js production build, HTTP checks for all routes, target pairing, F1-score gaps, interval boundaries and zero inclusion using the supplied bootstrap CSV. Live visual and interactive verification with the local dataset remains pending.

This update does not replace the homepage, inspection, or comparison pages.
