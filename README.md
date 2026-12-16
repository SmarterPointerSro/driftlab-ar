# Drift Lab 3.1

[Open the mobile AR demo](https://smarterpointersro.github.io/driftlab-ar/)

Capture eight overlapping views of a textured, stationary scene. Move sideways between photos and pause to capture. COLMAP reconstructs the scene from image measurements. The app aligns the reconstructed camera poses to 8th Wall, then relocalizes new frames against the resulting landmarks.

## Extraction modes

* **GPU SIFT** runs in a dedicated WebGPU worker. The shaders compute luminance, a separable Gaussian pyramid, DoG extrema, subpixel and scale refinement, orientation and 128-byte RootSIFT descriptors. CPU code selects up to 1,100 features, one per 4 × 4 pixel cell. This variant starts at native resolution and uses a single dominant orientation. Its output differs from COLMAP's CPU extractor.
* **CPU SIFT** uses the WASM extractor. Uncheck GPU SIFT to select it. It is also the startup fallback when worker WebGPU, pipelines or the warm-up fail.
* **JavaScript comparison** selects the older JS localizer and CPU extractor.

The header shows the selected backend after initialization. The same extractor runs for all eight photos and subsequent queries. Start a new map to change modes. Reset 8th keeps the current map and extractor.

Both C++ paths use the same WASM correspondence search, landmark voting and COLMAP pose estimation. Global SfM and PnP run on CPU. The worker's SIFT time includes GPU dispatch, readback and keypoint selection in GPU mode. Matching includes descriptor packing. Total time excludes camera acquisition and rendering. RMS is a reprojection error in pixels.

## Verification

Serve index.html, gpu-sift.mjs and wasm/ including the notices over HTTPS. To run the synthetic test in a clean checkout with Node and a WebGPU adapter, run

    npm install --no-save webgpu@0.6.2
    node test-gpu.mjs
    node test-gpu.mjs cpu
    node test-localizer.mjs

The first two runs use the application worker handler with eight synthetic views and three held-out views. They check registration, pose error, inlier counts and timing. The CPU run simulates missing WebGPU. These tests do not exercise mobile camera permissions, XR8 or phone GPU drivers.

To rebuild the WASM module follow .github/workflows/localizer.yml in a clean checkout. The build downloads pinned source revisions and runs test-localizer.mjs.
