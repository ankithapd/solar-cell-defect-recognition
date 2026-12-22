# SolarInspect homepage update

This is a small update for the previously supplied SolarInspect UI source code.

1. Extract the archive into the existing solar-cell-defect-recognition project root.
2. Allow replacement of frontend/src/app/page.tsx. If you have personally edited that file, back it up or merge your changes first.
3. Ensure frontend/public/images/solar-rooftop.webp is created.
4. Start the frontend as usual from frontend/ with npm run dev.

No new npm dependencies, backend changes, or model changes are needed.
The rooftop image is an original generated illustrative visual; it is not an ELPV specimen or experimental evidence. The actual held-out ELPV examples remain loaded from the local API below the hero.

Verified: TypeScript, Next.js production build, HTTP checks for all routes and the local image. Live rendered browser verification was unavailable in the build environment.
