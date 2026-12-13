# TraceAR（维护分支）

TraceAR 是一个面向移动端的**平面图像目标跟踪引擎**：把一张已知图片（海报、包装、卡片等）离线编译/服务器预编译成 `.tracear` 标记文件，运行时用摄像头识别它，并持续输出经过滤波的 6DoF 位姿，供 3D 内容挂载。

核心是用 Rust 写的纯计算内核，编译到 WebAssembly 后由 TypeScript SDK 在 Web Worker 中驱动；检测阶段的描述子匹配可选地在 WebGPU compute shader 上运行（wasm 自动回退）。同一份内核也可编译为原生库供移动端使用。本仓库是 [CagKebabi/TraceAR](https://github.com/CagKebabi/TraceAR)（MIT）的维护分支，从上游 `0.2.1` 分出，只保留引擎内核与薄封装层。当前版本 `0.4.6-photon.1`。

> 上游自 2026-08 起未再更新，本分支是持续维护的一条线。所有本地改动都在源码中带 `[Photon patch: ...]` 注释，并记入 [CHANGELOG.md](./CHANGELOG.md)。

## 主要特点

- **稳**：检测只在"获取目标"时做；其余帧用有状态的子像素 patch 跟踪（粗到细），配合恒速预测、Huber IRLS 加权 DLT 更新与多重门限，专门抑制手持抖动。位姿走 SE(3) One-Euro 滤波，渲染期再做延迟补偿。
- **准**：相机内参在线自标定（平面自约束 + 中位数 + 迟滞），不再假设固定 FOV；需要时可锁定为硬件焦距 × zoom。位姿求解带近正面旋转先验，缓解单平面的旋转歧义。
- **轻**：内核唯一依赖是 `nalgebra`；整包约 **118 KB gzip（含 wasm）**，CI 对 `dist` 设 300 KB gzip 硬上限。
- **多目标友好**：所有目标共享每帧特征与检测预算，空闲目标轮转重试；另有重复目标抑制（同一张实体照片不会被当成两个目标反复闪烁）。
- **可选的 GPU 匹配**：检测阶段的 Hamming 匹配可在 WebGPU compute shader 上并行执行，比较量越大收益越明显；无 WebGPU 时自动回退 wasm，行为不变。跟踪路径不经过 GPU（那里本来只有 ~2.5 ms）。
- **可验证**：内核有 85 个 Rust 测试（含检测/跟踪/多目标/重复的端到端测试），CI 跑 `cargo test`、wasm 构建、SDK 体积检查与 CLI 冒烟；仓库内还有 GPU/CPU 基准工具（见下文）。

## 与 MindAR 的主要差异

[MindAR](https://github.com/hiukim/mind-ar-js) 是该领域的先驱项目，走的是另一条工程路线。两者底层都是"特征 → 单应性 → 模板跟踪 → 滤波"，差别集中在工程取舍上：

| 维度 | TraceAR | MindAR |
| --- | --- | --- |
| 内核 | Rust → WASM(+SIMD)，TS SDK + Web Worker | JavaScript + TensorFlow.js 自定义 WebGL kernel + OpenCV.js WASM |
| 跟踪 | FAST + steer BRIEF 获取，**有状态 patch LK 跟踪**（粗到细） | SIFT 式 DoG + FREAK，逐帧匹配 + GPU 模板 NCC + ICP |
| GPU 加速 | 检测匹配可选 **WebGPU compute**（wasm 回退），跟踪不占用 GPU | 前处理/匹配/跟踪均走 tfjs **WebGL** fragment shader 伪 compute |
| 相机标定 | 平面自标定焦距，可锁定硬件焦距 | 固定 45° FOV，不标定 |
| 平滑与延迟 | SE(3) One-Euro（四元数 slerp）+ 渲染期预测/外推 | 对世界矩阵直接套 One-Euro，无延迟补偿 |
| 多目标 | 共享帧特征，检测预算摊薄；重复目标抑制 | 逐目标状态 + worker 内匹配，无重复目标抑制 |
| 包体/依赖 | ~118 KB gzip；内核只依赖 `nalgebra` | dev build >10 MB；依赖 tfjs / OpenCV.js / MediaPipe |
| 平台能力 | Web + 原生同源内核；仅薄 three.js 适配器 | 浏览器专用；内置 `MindARThree`、A-Frame 组件、UI 和在线标记编译 |
| 人脸/手势 | 无 | 有 MediaPipe 人脸跟踪、468 点 FaceMesh、blendshapes |

上游 README 曾给出同设备对比数据（marker 中心中位抖动，640 px 帧）：**1.9 px vs 5.5 px**，跟踪期 CV 约 2.5 ms/帧、检测约 20 ms。上游对比[Side-by-side with MindAR](https://cagkebabi.github.io/TraceAR/compare)。

**MindAR 是功能齐全、接入最省事的 Web AR 库；TraceAR 是专注跟踪稳定性、可移植性与体积的引擎。** 需要人脸跟踪、A-Frame 声明式组件，MindAR 更合适；追求低抖动、自标定、小包体和 Web/原生同源，TraceAR 的设计更对口。

## 快速开始

### 3D Demo（示例应用）

同级的 `TraceAR-3D-Demo` 是一个展示性项目：用**同一张照片**同时做两件事——TraceAR 生成标记并负责识别/位姿，SHARP 生成 3D Gaussian Splatting（3DGS）；浏览器里用 `@mkkellogg/gaussian-splats-3d` 把 3DGS 内容贴回照片，并支持陀螺仪 + 摇杆探索。

- 前端：Vite + TypeScript；SDK 以内置预编译 wasm 的形式随 demo 提供。
- 后端：FastAPI，提供 OpenVINO（CPU / Intel Arc）与 PyTorch（CUDA / CPU）两条 3DGS 推理路径。
- 注意：demo 不包含 Apple `ml-sharp` 源码、模型权重或转换产物，需要自行准备并遵守其许可；SHARP 模型为研究用途。该 demo 属于实验性尝试，陀螺仪 + 摇杆探索存在漂移，WebXR/ARCore 路线已放弃。

详见 `TraceAR-3D-Demo/README.md`。

### 安装

本项目通过 GitHub Release 以 tarball 发布（附 sha256），不发布到 npm：

```sh
npm i https://github.com/Dimerry/TraceAR/releases/download/<tag>/tracear-sdk-<tag>.tar.gz
```

SDK 需要 bundler。使用 **Vite** 时加一行，避免 dev server 预打包 SDK（会破坏 worker/WASM 资源 URL；生产构建不受影响）：

```ts
// vite.config.ts
export default defineConfig({
  optimizeDeps: { exclude: ["@dimerry/tracear-sdk"] },
});
```

CDN 直接引入暂不可用（worker 必须同源），摄像头需要 HTTPS（`localhost` 除外）。

### 1 · 编译标记

把目标图片离线编译成 `.tracear` 文件。推荐纹理丰富、非对称的图；大面积纯色和重复图案效果较差：

```sh
# 从仓库源码
node packages/tracear/bin/tracear.mjs compile poster.png            # -> poster.tracear
node packages/tracear/bin/tracear.mjs compile a.png b.png -o album.tracear  # 多标记包
node packages/tracear/bin/tracear.mjs pack a.tracear b.tracear -o album.tracear
```

也可以在浏览器里编译：

```ts
import { compileImage, packMarkers } from "@dimerry/tracear-sdk/compiler";
const { data } = await compileImage(imageFileOrCanvas); // Uint8Array (.tracear)
```

多目标开销很低：帧特征在所有标记间共享，空闲目标的检测被摊薄，十个目标每帧成本与一个接近。

### 2 · 开始跟踪

```ts
import { Tracear } from "@dimerry/tracear-sdk";

const tracker = await Tracear.create({
  container: document.querySelector("#ar")!, // SDK 会往里追加 <video>
  targets: ["/markers/poster.tracear"],
  targetWidthsMeters: [0.2], // 可选：物理宽度，决定位姿单位
  maxTracked: 1,             // 可选：独占模式，一次只跟踪一个目标
});

tracker.on("targetFound", ({ index }) => console.log("found", index));
tracker.on("targetLost", ({ index }) => console.log("lost", index));
tracker.on("update", (e) => {
  // e.homography: 标记像素 -> 处理帧像素（Float64Array, row-major 3x3）
  // e.pose: 滤波后的 6DoF 位姿与速度
  // e.tracking: 重检测帧为 false，跟踪帧为 true
});

await tracker.start();
```

渲染时按**显示时刻**取位姿，这样能抵消流水线延迟：

```ts
const m = tracker.poseAt(0, performance.now()); // column-major 4x4 | null
```

### 3 · three.js

```ts
import * as THREE from "three";
import { TracearThree } from "@dimerry/tracear-sdk/three";

const t3 = new TracearThree(tracker);
scene.add(t3.anchor(0));        // 把你的内容放进这个 Group
// 每帧（推荐用 video.requestVideoFrameCallback 驱动）：
t3.update();
renderer.render(scene, t3.camera); // 相机投影跟随自标定内参
```

锚点空间：原点在标记中心，X 向右、Y 向上、Z 指向标记外侧；1 单位 = 标记的物理宽度（未设置时为 1 个标记宽）。

### 约定

- 单应性是 row-major 3×3，映射**标记像素 → 处理后帧像素**（`p' = H·(x,y,1)`，再除以 w）。
- 位姿把以标记为中心的物体坐标系映射到 **OpenCV 风格相机系**（X 右、Y 下、Z 前）；`tracear/three` 负责转成 WebGL 约定。
- 内参由跟踪视图在线估计（`tracker.intrinsics()`），初值为典型手机 FOV；长边比例定义使横竖屏旋转不敏感。

### 焦距锁定

自标定会在里程碑上跳变，导致叠加内容整体缩放（"呼吸"）。SDK 支持把焦距锁到已知值，例如硬件内参 × 当前 zoom：

```ts
// f_px / max(captureWidth, captureHeight)，典型范围 0.4–2.5
tracker.setFocalRatio(fPx / Math.max(imageWidth, imageHeight));
// 用户缩放时：baseRatio * effectiveZoom

tracker.clearFocalRatio();            // 恢复自标定（保留已积累的样本）
tracker.focalRatio;                   // 当前 f / 长边，null = 还没有结果
tracker.focalLocked;                  // 是否处于锁定状态
tracker.on("focalRatioChange", ({ ratio, locked, source }) => { /* ... */ });
```

锁定时忽略所有观测，错误的初值不会自愈；`stop()` / `reset()` 不解锁，必须显式 `clearFocalRatio()`。运行中改值会让已有滤波状态产生一次视觉跳变。也可以在 `Tracear.create()` 里用 `initialFocalRatio` 在首帧前锁定。

### GPU 加速（可选）

检测阶段的描述子匹配可以在 WebGPU compute shader 上运行：wasm 抽取共享帧特征并决定本帧要检测哪些目标，GPU 并行完成 Hamming 搜索（最优/次优 + 尺度感知的 ratio test），只把少量候选匹配交回 wasm 做 RANSAC、位姿与滤波。

```ts
const tracker = await Tracear.create({
  container,
  targets: ["/markers/poster.tracear"],
  preferGpu: true,         // 默认 true；false 强制 wasm
  maxDetectPerFrame: 16,   // 每帧最多检测多少个目标（默认 2）
  priorityAttempts: 0,    // 近期丢失目标的重试上限（默认 2）
});
tracker.backend;          // "webgpu" | "wasm"（实际生效的后端）
tracker.on("gpuFallback", ({ message }) => console.warn("GPU 回退:", message));
tracker.on("frameProcessed", ({ ms }) => { /* 每帧 worker 耗时，含未命中帧 */ });
```

- 无 WebGPU（旧 Android / iOS < 26）或 shader 失败时自动回退 wasm，并且**同一帧不会丢失**；`detectImage()` 一次性检测仍走 wasm。
- 实测（Honor WIN / Adreno / Chrome 158）：WGSL 与 CPU 参考实现逐位一致；匹配阶段在高比较量下快 20–50×（50 个 512px 目标约 9750 万次比较，GPU 47 ms）；整帧检测端到端提升约 1.4–1.7×（取多次交错运行的最小值），跟踪路径无收益。
- **双 worker 模式下 GPU 同样可用**：`dualWorker: true` 时检测 worker 自己初始化 WebGPU matcher（跟踪 worker 保持 wasm），匹配与 RANSAC 都在检测 worker 内完成；`tracker.backend` 会在检测 worker 就绪后变为 `"webgpu"`。GPU 失败只影响检测，跟踪帧不受影响。
- K20 Pro（Android 17 / Chrome 151，`detectionProcessSize: 640`，隐藏目标强制每帧检测，24 次检测中位）：8 个 marker **92.5 → 69.6 ms**，16 个 marker **169.1 → 109.7 ms**；跟踪帧保持 6–8 ms。可见目标采集 272 ms。
- 注意：ROI 数字变焦仍走单 worker wasm，和双 worker / GPU 互斥（小目标和大规模多目标分别优化，不叠加）。

### ROI 数字变焦（小目标 / 远距离）

小目标的主要瓶颈是处理帧里的目标像素太少。ROI 会把指定区域从摄像头原图裁出并放大到处理帧长边，让检测和跟踪都拿到更多像素：

```ts
const tracker = await Tracear.create({
  container,
  targets: ["/markers/poster.tracear"],
  roi: { x: 0.25, y: 0.25, width: 0.5, height: 0.5 }, // 归一化到完整处理帧
});

// 运行时调整 / 关闭
tracker.setRoi({ x: 1 / 3, y: 1 / 3, width: 1 / 3, height: 1 / 3 });
tracker.clearRoi();
```

- ROI 坐标归一化到**完整处理帧**（0..1），不是摄像头原始分辨率。
- 跟踪/检测在放大后的 ROI 上进行，但返回的 `homography`、`pose`、`focalRatio`、`intrinsics()` 仍然是**全帧坐标**。
- ROI 模式使用单 worker wasm 路径；会自动关闭 WebGPU matcher 和可选的检测 worker。
- 经验：处理帧里目标至少 **120 px** 才比较稳，**160 px** 更稳。目标 40 px 时建议 3–4× ROI；80 px 时 2× ROI 即可。
- 固定 ROI 适合目标基本不动、或由业务自己按需调用 `setRoi()` 的场景。目标会移动时用下面的自动跟随。

K20 Pro 实测（320px marker、640×480 处理帧）：40 px 目标整帧 **0/12** 检出，2× ROI **12/12**；80 px 目标整帧能短暂捕获但跟踪 0 帧，2× ROI（160 px）稳定跟踪 **27/27**。

### ROI 自动跟随（移动目标）

固定 ROI 在目标移动或手持平移时会很快丢失。`roiFollow` 让 ROI 每帧根据目标在**全帧**里的投影四边形重新计算（四周留出 `roiPadding` 边距），检测和跟踪始终在跟随目标的高倍率裁切上进行：

```ts
const tracker = await Tracear.create({
  container,
  targets: ["/markers/poster.tracear"],
  roiFollow: true,                                   // 开启自动跟随
  roi: { x: 0.25, y: 0.25, width: 0.5, height: 0.5 }, // 可选：初始 ROI（省略则从全帧开始）
  roiPadding: 0.75,                                  // 四周留白 = 目标尺寸 × 0.75（默认）
  roiFollowIndex: 0,                                 // 可选：只跟随某个目标；默认跟随质量最高的目标
});

tracker.roiFollowing;          // true
tracker.roi;                   // 当前实际使用的 ROI（每帧更新）
tracker.setRoiFollow(false);   // 停止跟随，保留当前 ROI
tracker.setRoi({ x: 0, y: 0, width: 1, height: 1 }); // 手动 ROI 会自动关闭跟随
```

- 跟随在 SDK 主线程每帧计算，ROI 作用于**下一帧**；30 fps 下就是约 33 ms 的延迟，目标快速移动时建议把 `roiPadding` 调到 **1.0–1.5**。
- 目标丢失后 ROI 每帧放大 **1.35×**（约 5–6 帧回到全帧）以重新捕获，捕获后再收紧回目标。
- 重新捕获的上限由“目标在更大裁切里是否还检测得到”决定：40 px 目标退到全帧基本检测不到，所以它丢失后需要重新进入附近区域，或业务用 `setRoi()` 重新指过去；80 px 以上目标全帧仍可捕获。
- 跟随使用单 worker wasm 路径，和固定 ROI 一样会关闭 WebGPU matcher 与检测 worker。

Headless Chromium SDK 基准（`bench/gpu-vs-cpu/roi-sdk.html`，640×480，合成场景，目标 ±220 px 扫动，30 fps）：

| 配置 | 找到帧 | 找到且跟踪 | 远端（|dx|>170 px）跟踪 |
|---|---:|---:|---:|
| 40 px 固定 4× ROI | 7.6% | 0.8% | 0% |
| 40 px 自动跟随 | 98.1% | 81.0% | 83.3% |
| 80 px 固定 2× ROI | 57.1% | 31.9% | 0% |
| 80 px 自动跟随 | 100% | 84.5% | 91.5% |

160 px 目标被完全遮挡 500 ms：ROI 自动放大到全帧，遮挡解除后 **60 ms** 重新捕获并恢复跟踪。


## 构建与测试

Rust 内核（host 测试）：

```sh
cd core && cargo test
```

Web SDK（需要 Rust、wasm-pack、Node 20+）：

```sh
npm install
npm run build:wasm   # core -> packages/tracear/src/wasm
npm run build:sdk    # 类型检查 + dist
```

GPU/CPU 基准（手机浏览器，详见 `bench/gpu-vs-cpu/README.md`）：

```sh
python3 bench/gpu-vs-cpu/server.py /home/dimerry/TraceAR
adb reverse tcp:8000 tcp:8000
# 在手机 Chrome 打开 http://localhost:8000/bench/gpu-vs-cpu/
```

## 版本与发布

发布 tag 为 `vX.Y.Z-photon.N`。两个下游 AR 客户端（PhotonCamera-ar-portrait、ar-portrait）pin 同一个 tag，以保证内核版本一致；它们只作为消费方出现，本仓库的重心始终是引擎本身。tag 只在 `cargo test` 通过且 wasm SDK 构建成功后才打；发布产物（`tracear-sdk-<tag>.tar.gz` + sha256）由 CI 附加到 GitHub Release。


## 许可

MIT。原版权声明保留在 [LICENSE](./LICENSE)。
