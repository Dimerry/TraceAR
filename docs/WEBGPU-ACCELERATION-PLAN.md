# WebGPU Compute 加速方案（草案）

> 状态：方案文档，尚未实施。代码中目前**没有** GPU compute 实现。
> 范围：浏览器端 WebGPU compute 加速图像目标识别；**不含**跟踪 GPU 化、原生 GPU 化。

## 1. 目标与边界

### 目标

用 WebGPU compute 加速 TraceAR 识别流程中最耗时的描述子匹配阶段，让"每帧可承受的比较次数"显著提高，同时：

- 公共 TS API 保持兼容；
- 旧设备静默回退到现有 wasm CPU 路径；
- 已编译 `.tracear` 的字节语义不变；
- 结果可验证（CPU/GPU parity）。

### 明确不做（舍弃的阶段）

- **跟踪阶段 GPU 化**：当前 40 patch × 81 px、约 2.5 ms/帧，WebGPU dispatch + `mapAsync` 往返可能比计算本身更贵。本方案不包含此阶段。
- **原生 GPU 化**：wgpu / Vulkan / Metal 经 JNI 的改造属于另一个项目，本方案不包含。
- 不引入 TensorFlow.js，不照搬 MindAR 的 WebGL fragment-shader 伪 compute。

## 2. 现状与瓶颈

| 事实 | 代码位置 |
| --- | --- |
| 单 Web Worker 拥有 wasm 引擎，帧忙时直接丢帧 | `packages/tracear/src/index.ts:417-474` |
| Worker 里唯一的 GPU 用途是 WebGL1 `texImage2D` + `readPixels` 把像素下载到 wasm | `packages/tracear/src/worker.ts:82-122` |
| 没有任何 shader / compute 代码，没有线程，wasm SIMD128 只在编译期开启 | `core/.cargo/config.toml` |
| Hamming 匹配是最大并行热点：帧描述子 ≤ ~1400 × 标记描述子 ~2000 ≈ **280 万次** 256-bit XOR+popcount / 检测帧 | `core/tracear-core/src/matcher.rs:25-79` |
| 比较数量由硬编码预算决定，不由硬件决定 | `max_features_per_level=350`、`max_features_per_scale=200`、`ransac_iters=500`（`marker.rs` / `detector.rs`） |
| 检测帧 ~25 ms、跟踪帧 ~2.5 ms（README/CHANGELOG 自测数据，非本方案复现） | `CHANGELOG.md` |
| 已编译标记依赖逐位精确的整数 box blur | `core/tracear-core/src/image.rs:286-310` |

结论：**GPU 能让比较更快，但不会自动让比较更多**；要提高数量必须同时调预算，且要评估 RANSAC 成本与鲁棒性。

## 3. 平台前提（2026）

- WebGPU compute 已在主流浏览器落地：Android Chrome 121+（Android 12+，较新 ARM/高通 GPU；Imagination 需更新版本）、iOS Safari 26+；旧设备没有 WebGPU。
- Worker 内通过 `WorkerNavigator.gpu` / `self.gpu` 访问，`OffscreenCanvas` 可 `getContext("webgpu")`。
- wasm 不能直接持有 `GPUBuffer` / `GPUTexture`，必须经 JS 胶水；两者之间**没有零拷贝**。
- 移动端 `maxStorageBufferBindingSize` / `maxComputeWorkgroupStorageSize` 等限制必须在运行时申请并检查。
- 覆盖不足是硬约束：**CPU fallback 是方案的组成部分，不是可选项**。

## 4. 架构决策

### 4.1 GPU 设备放在现有 Worker

MindAR 的 GPU 计算在主线程（tfjs WebGL），Worker 只做匹配和位姿（`controller.js:4-8,27-28`、`controller.worker.js:1-2`）。TraceAR 相反：wasm 引擎已在 Worker（`worker.ts:67`）。因此：

> 在现有 Worker 内创建 WebGPU device，与 wasm 引擎同处一个 Worker；不跨线程传递 GPU 对象。

好处：复用现有帧泵、丢帧策略、结果回传协议；公共 API 不变。
代价：必须显式管理 wasm 线性内存 ↔ GPU buffer 的拷贝。

### 4.2 只把匹配放 GPU，帧侧 CV 留在 wasm

阶段 1 的数据流：

```
VideoFrame ──► (可选) copyExternalImageToTexture ──► GPU texture
                                                      │
wasm: 灰度 / pyramid / FAST / BRIEF（位精确不变）       │
     └─► 帧描述子 Q（≤1400×32B ≈ 45KB） ──upload─────┤
                                                      │
标记描述子 T（~2000×32B ≈ 64KB，init 时一次上传）       │
                                                      │
WebGPU compute: Hamming + best/second + ratio test    │
                                                      │
回读候选匹配（≤~2000 条 × 12B ≈ 24KB）───────────────┘
                                                      │
wasm: RANSAC 单应性 → 位姿 LM → SE(3) 滤波             │
                                                      │
Worker → 主线程：现有 RESULT_STRIDE = 37 结果           │
```

要点：

- 每帧上传 ~45 KB、回读 ~24 KB，30 fps 约 2 MB/s，可忽略；
- 帧侧 CV 仍在 wasm，`.tracear` 的整数 blur 语义完全不受影响；
- RANSAC / 位姿 / 滤波 / 调度 / 重复抑制全部留在 CPU；
- 不物化 2.8M 个距离的 buffer（~11 MB/帧），而是在 workgroup 内 reduction。

## 5. WGSL 匹配 kernel 设计

- 描述子 `[u64;4]` 在 CPU 侧拆成 `8 × u32` 存入 storage buffer；WGSL 用 `countOneBits(u32)` 做精确 popcount，避免浮点精度问题。
- 每个 workgroup 负责一个 query，线程分块遍历 T 个标记描述子，workgroup 共享内存 reduction 求最小与次小距离。
- 复用现有语义：`match_max_dist = 64`、Lowe ratio `0.7`、次近邻在标记空间相距 ≥ 8 px 的 veto（`matcher.rs`）。
- 输出：通过 ratio test 的候选匹配（query 索引、train 索引、距离）；Hough / RANSAC 仍在 wasm。

## 6. 唯一的核心改动：拆开 wasm API

现有 `process_rgba` / `process_yplane` 是同步、一步到位函数（`core/tracear-wasm/src/lib.rs:175-208`），无法插入异步 `mapAsync`。

WebGPU 路径需要三步：

```
wasm: extract_frame_features() -> { Q descriptors, positions }   // CPU，同步
TS:   await gpu.match(Q, T) -> candidates                        // 异步
wasm: process_with_matches(candidates, timestamp) -> 37×N 结果   // CPU，同步
```

- 保留原 `process_rgba` / `process_yplane` 作为 CPU fallback，行为不变；
- 新增方法只在 WebGPU 路径调用；
- 候选匹配以 `Uint32Array` 传回 wasm，避免重复计算描述子和匹配；
- 状态机（跟踪/滤波/焦距/调度）全部留在 wasm。

这是方案的必要工程代价，也是阶段 1 的主要工作量。

## 7. 分阶段路线

### 阶段 0 — 测量与基线（先做）

- 跑 `core/tracear-core/examples/bench_profile.rs`，确认 25 ms 检测中各阶段占比；
- 在 worker 结果里加内部计时字段：`gpuMs` / `uploadMs` / `matchCount`（不改公共 API）；
- 建立真机矩阵：Android ARM / 高通、旧 Android、iOS 26+ 与 iOS <26。

### 阶段 1 — WebGPU 匹配试点（主交付）

- 实现"帧描述子上传 → WGSL Hamming → 候选回读 → wasm 续算"；
- init 时上传全部标记描述子；
- shader 预热：用伪数据跑一次，避免首帧卡顿；
- 回退按**特征级**降级：无 WebGPU / adapter 失败 / 超限 / shader 编译失败 → 直接走原 wasm `process_rgba`；
- 公共 API 只增加可观测信息（见第 8 节）。

### 阶段 1.5 — 提高比较数量（可选，阶段 1 验证后决定）

- 逐步提高 `max_features_per_level` / `max_features_per_scale`，默认关闭、开关控制；
- 每次调整都测检测率、RANSAC 入点数、抖动、丢失率；
- 若鲁棒性下降则回退预算，GPU 的收益只体现在"同样预算下更快"。

### 阶段 2 — 帧侧 GPU 化（谨慎，有前置条件）

- 把灰度转换、金字塔、FAST、BRIEF 搬到 GPU，描述子不离开 GPU；
- **前置条件**：解决 `.tracear` 位精确 blur 兼容——WGSL 复刻整数运算并写 parity 测试，或重新编译全部标记；
- 没有这个前置条件不启动本阶段。

## 8. 借鉴 MindAR 的设计（但不照搬）

| MindAR 的好设计 | 本方案的用法 |
| --- | --- |
| 大并行放 GPU、只回读极小结果（NCC `argMax` 后只回读 `matchingPoints` / `sim`，`tracker.js:75-76,238-245`） | Hamming 匹配只回读候选匹配 ~24 KB/帧 |
| 视频帧直接上传纹理、GPU 内转灰度（`input-loader.js:61-85`） | 阶段 2 采用；阶段 1 保持 wasm 灰度 |
| 同算法双后端 + CPU 实现（`kernels/webgl` 与 `kernels/cpu`） | WebGPU kernel + 现有 wasm CPU 路径，双路径 parity 测试 |
| shader 预热 `dummyRun()`（`tracker.js:49-54`） | init 时预热 WGSL pipeline |
| 移动端精度规避（`PRECISION_ADJUST=1000`，`tracker.js:12-16`） | 描述子用 u32 整数，天然规避；但仍检查移动端 buffer 限制 |

| 不照搬 MindAR 的部分 | 原因 |
| --- | --- |
| tfjs WebGL fragment-shader 伪 compute | 用 WebGPU compute；不引入 tfjs 重依赖 |
| GPU 在主线程、匹配在 Worker | wasm 引擎已在 Worker，GPU 也留在 Worker |
| SIFT/FREAK + 固定 FOV 整套算法 | 保持 TraceAR 的 FAST/BRIEF + 自标定路线 |
| 编译器用同一套 kernel 保证字节语义 | `.tracear` 依赖整数 blur，必须保持 CPU 位精确 |

## 9. API 与兼容性

公共 API 尽量不变，只加可观测信息：

- `TracearConfig.preferGpu?: boolean`（默认 `true`），便于 A/B 测试；
- `Tracear.backend: "wasm" | "webgpu"` getter；
- `gpuFallback: { code, message }` 事件；
- `TracearError.code` 扩展 `GPU_UNAVAILABLE` / `GPU_INIT_FAILED`。

WebGPU 不可用时必须静默回退，不能导致 AR 无法启动。

## 10. 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| WebGPU 覆盖窄（旧 Android / iOS <26） | 强制 CPU fallback；feature detect adapter 与 requiredLimits |
| wasm ↔ GPU 拷贝 | 每帧仅 45 KB 上传 + 24 KB 回读；双缓冲隐藏 `mapAsync` 延迟 |
| `VideoFrame` 能否直接作为 `copyExternalImageToTexture` source | **需原型验证**；不行则退到 `ImageBitmap` 路径 |
| 移动端 storage buffer 限制 | 只申请需要的 limit；workgroup 分块 reduction，避免物化 11 MB 距离表 |
| CPU/GPU 结果不一致 | parity 测试：同一合成帧比较匹配集合与最终单应性，应一致或在阈值内 |
| `.tracear` 位精确 blur（阶段 2） | 前置 parity 测试或全量重编译标记 |

## 11. 验证指标

在真机（而非估计）上记录：

- 检测帧耗时、匹配阶段耗时、上传/回读耗时；
- 每帧可处理目标数、候选匹配数上限；
- 抖动、目标丢失率、误匹配率；
- WebGPU 初始化失败与运行时回退触发率。

## 12. 待确认的决策点

1. 是否接受拆 wasm API（`extract_frame_features` + `process_with_matches`）？这是异步 GPU 的必要条件，也是阶段 1 的主要工作量。
2. 是否同意阶段 2 暂缓，先只做匹配试点并用数据决定是否继续？
