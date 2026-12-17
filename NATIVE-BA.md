# Drift Lab 3.8 · native priors experiment

Open [native.html](https://smarterpointersro.github.io/driftlab-ar/native.html?v=38) over HTTPS. [3.7](https://smarterpointersro.github.io/driftlab-ar/gravity.html?v=37) stays on its original WASM binary.

## Map creation

1. Record eight views. Save the captured world-to-camera transform, projection intrinsics, keypoints, descriptors and pairwise matches. Rescale 2D coordinates about each principal point to share a single reference pixel grid.
2. Before geometric verification, pass the common initial focal length, fixed principal point, camera centers and camera-frame down vectors to `dl_priors_set`. Camera centers use `-Rᵀt`. Down is `R · (0, -1, 0)` in CV coordinates. Coordinates are Cartesian, with 0.03 m per-axis position standard deviation, assuming XR absolute scale.
3. Use COLMAP's gravity-aligned rotation averaging. The global mapper performs BA with the shared SIMPLE_RADIAL camera, fixed principal point and variable focal length and k1. The input focal length is an initialization, with no custom focal residual.
4. Run COLMAP's built-in pose-prior BA on the registered cameras and points. This adds position priors with their covariance. Gravity is not a hard constraint on this final BA. There is no custom rotation, focal or distortion penalty in the mapper.
5. Reject non-metric results or unstable calibrations. COLMAP may fall back to gauge fixing when initial prior alignment fails. The application tests the returned metric camera centers and scale, then fits a residual similarity for registration to the eight captured XR poses. Use the optimized points and retain tracks with at least three consistent observations.
6. Invert the fitted radial model on query pixels before pinhole PnP. Keep the existing 3.7 four-DoF localization and stability checks. Apply the forward radial model to the map overlay and diagnostics. Native XR points stay in the original projection. This estimates residual distortion of the rendered feed, not a physical calibration of the bare sensor.

## State for future updates

The worker retains feature data, poses, observations and matches for the eight views. It initializes the localizer only after a candidate passes quality checks. It does not keep the full mapping images or append queries automatically. The native in-memory database closes after each reconstruction. A later rolling-window implementation must bring poses after a reset back to the original map frame, validate against independent views and preserve the anchor when swapping localizers.

## Build and regression

Run the repository build workflow with `native-priors.py` next to `build-localizer.sh`. The latter patches the pinned upstream wrapper and builds the usual wasm artifact. Extract the artifact into `wasm38/` for this page. Do not overwrite the baseline `wasm/` used by older demos. Run `node test-native.mjs` (Node 22+) from the repository root. This regression uses known 3D projections and synthetic descriptors, including nonzero radial distortion.
