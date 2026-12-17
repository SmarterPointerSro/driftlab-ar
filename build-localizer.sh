#!/usr/bin/env bash
set -euo pipefail
export CMAKE_BUILD_PARALLEL_LEVEL=3
export COLMAP_WASM_DIR="$RUNNER_TEMP/colmap-build"
git init -q upstream
git -C upstream fetch --depth 1 https://github.com/obraia/colmap-wasm.git ec1f1bc2ecac44d7d110edef9eb297419be57cfb
git -C upstream checkout --detach FETCH_HEAD
cd upstream
python3 ../native-priors.py # v3.9 final BA refines cx, cy
trap 'for f in "$COLMAP_WASM_DIR"/build/*.log; do tail -15 "$f" || true; done' ERR
printf '\n' >>native/entry/web.cc
cat ../localizer.cc >>native/entry/web.cc
sed -i 's/_cw_map_end$/_cw_map_end,_dl_init,_dl_frame,_dl_result,_dl_ids,_dl_features,_dl_priors_set/' native/entry/CMakeLists.txt
sed -i 's/cmake --build \$B\/colmap >>/cmake --build $B\/colmap --target colmap_web >>/' native/build.sh
node scripts/build-wasm.mjs
mkdir -p ../wasm
cp wasm/colmap.{mjs,wasm} THIRD_PARTY_NOTICES.md LICENSE* ../wasm/
node -e 'const fs=require("fs"); const m=new WebAssembly.Module(fs.readFileSync("wasm/colmap.wasm")); const js=fs.readFileSync("wasm/colmap.mjs","utf8"); for(let f of ["_dl_priors_set","_dl_frame","_dl_init","_dl_ids","_dl_result"])if(!js.includes(f))throw Error(f)'
cd ..
node test-localizer.mjs

