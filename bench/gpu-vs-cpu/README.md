# GPU vs CPU bench (phone)

Browser benchmarks for the WebGPU acceleration plan
(`docs/WEBGPU-ACCELERATION-PLAN.md`). Both pages POST their JSON results to the
local server, so nothing has to be read off the phone screen.

## Pages

| Page | Measures |
| --- | --- |
| `matching.html` | Exhaustive 256-bit Hamming matching (best + second best per query): CPU JS vs WebGPU compute for Q×T = 350×2000, 1400×2000, 1400×8000, 1400×32000. Reports GPU compute time, GPU total time (incl. readback), speedup and a parity check against the CPU result. |
| `fullframe.html` | Full-frame `detectImage()` through the real SDK: marker source 256/512/1024/2048 px × frame long side 320/480/640/960/1280. Larger markers add pyramid scales (= more compiled descriptors T); larger frames raise frame-side cost and Q. Reports wall ms, worker ms, found count and inliers. |

## Run

```sh
# 1. Toolchain (this machine)
export PATH=$HOME/.local/bin:/vol1/@appshare/fn-deepseek-harness/opt/gcc12/bin:/vol1/@appshare/fn-deepseek-harness/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:/vol1/@appshare/fn-deepseek-harness/opt/tracear:$PATH

# 2. Build the SDK once (only needed for fullframe.html)
cd /home/dimerry/TraceAR
npm run build:wasm && npm run build:sdk

# 3. Serve the repo root
python3 bench/gpu-vs-cpu/server.py /home/dimerry/TraceAR

# 4. With the phone connected over adb
adb reverse tcp:8000 tcp:8000
adb shell am start -a android.intent.action.VIEW -d http://localhost:8000/bench/gpu-vs-cpu/matching.html
```

`localhost` is a secure context, so WebGPU (and the camera, if a page ever
needs it) works without HTTPS. On iOS there is no `adb reverse`; open the
server's LAN address instead and accept that WebGPU needs iOS 26+.

Results land in `results/<timestamp>.jsonl` (one JSON object per line).

## Notes

- WebGPU coverage is not universal: Android needs 12+ and a recent
  ARM/Qualcomm GPU (Chrome 121+), iOS needs 26+. `matching.html` reports
  "WebGPU unavailable" and still measures CPU in that case.
- The comparison count is raised here through marker resolution and frame
  size, because the feature budgets are compile-time constants today. Once
  runtime budget knobs exist, add them to the sweep.
- Interpret `matching.html` as the GPU ceiling for the matcher, and
  `fullframe.html` as where the CPU time actually goes end to end. GPU value
  is only proven if the matcher share is large and the GPU speedup survives
  readback.
