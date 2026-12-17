# Drift Lab 3.9 · shared principal point

[Open 3.9](https://smarterpointersro.github.io/driftlab-ar/principal.html?v=39) · [3.8 control](https://smarterpointersro.github.io/driftlab-ar/native.html?v=38)

The 3.8 pipeline in NATIVE-BA.md applies with one change to the COLMAP solver. Keep the principal point at the XR initialization through global mapping. Enable refine_principal_point in the final joint position-prior BA on all registered views. That solve estimates shared f, cx, cy and k1 along with poses and landmarks. The downstream 4 DoF solver keeps that calibration fixed.

The worker stores the estimated principal point displacement divided by the original XR focal length, independently per axis. Each new view converts those offsets to the current pixel grid. The same offsets apply to ray casting, SIFT coordinate undistortion, PnP, map vertices and pixel diagnostics. Native XR world points keep the original projection. A center outside the image or a displacement exceeding 10% of the width or height on the corresponding axis rejects the map. This threshold is an experimental safeguard, not a confidence interval.

Run the build workflow at this revision and extract the artifact to wasm39/. Keep wasm38/ unchanged. Run node test-principal.mjs with Node 22+ for a known shifted center and a held-out query. Comparing the identical synthetic input with the 3.8 WASM build isolates the effect of freeing the principal point. No continuous recalibration is performed.
