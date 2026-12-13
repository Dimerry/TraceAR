/// <reference lib="webworker" />
/**
 * Detection worker: owns the WASM engine so the main thread never blocks on
 * CV work. Frames arrive as transferred RGBA buffers; results go back as a
 * transferred Float64Array (RESULT_STRIDE values per marker, see wasm crate).
 */
import init, { Engine } from "./wasm/tracear_wasm.js";
import { GpuMatcher, type GpuFrameSource } from "./gpu-matcher.js";

export interface InitMessage {
  type: "init";
  markers: ArrayBuffer[];
  /** Physical width per marker (meters or any unit; poses use the same unit). */
  widths: number[];
  /** Cap on simultaneously tracked markers (0/undefined = unlimited). */
  maxTracked?: number;
  /** Optional focal lock (f / long side) applied before the first frame. */
  focalRatio?: number;
  /** Try the WebGPU matcher (default true); false forces the wasm path. */
  preferGpu?: boolean;
  /** Max full-detection attempts per frame across lost markers. */
  maxDetectPerFrame?: number;
  /** Max recently-lost markers retried per frame (within the budget). */
  priorityAttempts?: number;
  /** Run detection in a second worker (default false). */
  dualWorker?: boolean;
  /** Long-side cap for the detection worker's frames (default 320). */
  detectionProcessSize?: number;
  /** Optional normalized ROI for digital zoom (single-worker mode). */
  roi?: RoiRect;
}

/** Normalized ROI in the full processed frame (0..1). */
export interface RoiRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Enable/clear ROI digital zoom at runtime. */
export interface SetRoiMessage {
  type: "setRoi";
  roi: RoiRect | null;
  requestId?: number;
}

/** Lock the focal ratio (f / long side), or resume self-calibration with null. */
export interface SetFocalRatioMessage {
  type: "setFocalRatio";
  ratio: number | null;
  requestId?: number;
}

export interface FrameMessage {
  type: "frame";
  /** RGBA pixels (canvas fallback path)… */
  buf?: ArrayBuffer;
  /** …or a GPU-side bitmap (readback happens here in the worker)… */
  bitmap?: ImageBitmap;
  /** …or, fastest, a WebCodecs VideoFrame: for YUV camera formats the luma
   * plane is used directly as grayscale — no canvas, no color conversion. */
  videoFrame?: VideoFrame;
  /** Target (processed) size — homographies come back in this pixel space. */
  width: number;
  height: number;
  timestamp: number;
  /** Set for one-shot detectImage() calls; echoed back in the result. */
  requestId?: number;
}

export interface ReadyMessage {
  type: "ready";
  /** [width, height] per added marker. */
  markerSizes: [number, number][];
  /** True when the WebGPU matcher is active (false = wasm CPU path). */
  gpu: boolean;
  /** True when the caller requested the two-worker mode. */
  dualWorker: boolean;
}

/** Actual worker mode after the detection worker either became ready or was
 * disabled (initialization failed, crashed, or the frame path is unsupported). */
export interface WorkerModeMessage {
  type: "workerMode";
  mode: "single" | "dual";
}

/** Timing of one detection-worker job (including its frame readback). */
export interface DetectionProcessedMessage {
  type: "detectionProcessed";
  ms: number;
  timestamp: number;
  requestId: number;
  count: number;
}

/** The detection worker failed; the tracking worker is back on the single
 * worker path. */
export interface DetectionFallbackMessage {
  type: "detectionFallback";
  message: string;
}

/** The WebGPU matcher broke mid-session; the wasm path takes over. */
export interface GpuFallbackMessage {
  type: "gpuFallback";
  message: string;
}

/** Matcher backend in use by the worker that runs detection. In two-worker
 * mode this arrives asynchronously once the detection worker is ready. */
export interface BackendMessage {
  type: "backend";
  gpu: boolean;
}

export interface ResultMessage {
  type: "result";
  /** RESULT_STRIDE (37) f64 per marker; slot 36 is the current focal ratio. */
  data: Float64Array;
  ms: number;
  timestamp: number;
  width: number;
  height: number;
  requestId?: number;
}

/** acknowledgement for setFocalRatio; ratio is null when unlocking. */
export interface FocalRatioMessage {
  type: "focalRatio";
  ratio: number | null;
  locked: boolean;
  requestId?: number;
}

export type TracearErrorCode = "INVALID_FOCAL_RATIO" | "WORKER_INIT_FAILED";

export interface ErrorMessage {
  type: "error";
  message: string;
  code?: TracearErrorCode;
}

/** The VideoFrame path is unusable here (format/API) — use bitmaps instead. */
export interface FallbackMessage {
  type: "fallback";
}

const post = (
  msg:
    | ReadyMessage
    | ResultMessage
    | FocalRatioMessage
    | ErrorMessage
    | FallbackMessage
    | GpuFallbackMessage
    | BackendMessage
    | WorkerModeMessage
    | DetectionProcessedMessage
    | DetectionFallbackMessage,
  transfer: Transferable[] = [],
) => (self as unknown as Worker).postMessage(msg, transfer);

// ---------------------------------------------------------------------------
// WebGPU Hamming matcher.
//
// One workgroup per query descriptor: pass 1 finds the best train descriptor,
// pass 2 the best one outside the best descriptor's marker-space neighborhood
// (the scale-aware ratio test), then thread 0 applies max-distance and ratio
// checks. Reads back only [accepted, train, distance] per query; RANSAC and
// everything else stay in wasm.
// ---------------------------------------------------------------------------

const invalidFocalRatio = () =>
  post({
    type: "error",
    code: "INVALID_FOCAL_RATIO" as const,
    message: "tracear: focal ratio must be a finite number > 0 (or null to resume self-calibration)",
  });

let engine: Engine | null = null;
// onmessage is async; a control message can arrive while init() is pending.
// Keep only the latest request — it reflects the caller's final intent.
let pendingFocal: SetFocalRatioMessage | null = null;
let roi: RoiRect | null = null;

// ---------------------------------------------------------------------------
// Detection worker (two-worker mode).
//
// The tracking worker owns all state; this nested worker only runs feature
// extraction + matching + RANSAC for the marker indices the scheduler picked.
// It keeps only the newest request, so a slow detection never queues frames.
// ---------------------------------------------------------------------------

interface DetectInitMessage {
  type: "init";
  markers: ArrayBuffer[];
  maxProcessSize: number;
  /** Try the WebGPU matcher in the detection worker (default true). */
  preferGpu: boolean;
}
interface DetectFrameMessage {
  type: "detect";
  /** Camera fast path. */
  videoFrame?: VideoFrame;
  /** Fallback path: RGBA at width x height. */
  buf?: ArrayBuffer;
  width?: number;
  height?: number;
  outWidth: number;
  outHeight: number;
  frameWidth: number;
  frameHeight: number;
  timestamp: number;
  requestId: number;
  attempts: Uint32Array;
}
interface DetectResetMessage {
  type: "reset";
}
interface DetectResultMessage {
  type: "detections";
  requestId: number;
  timestamp: number;
  width: number;
  height: number;
  frameWidth: number;
  frameHeight: number;
  records: Float64Array;
  ms: number;
}
interface DetectReadyMessage {
  type: "ready";
  gpu: boolean;
}
interface DetectGpuFallbackMessage {
  type: "gpuFallback";
  message: string;
}
interface DetectErrorMessage {
  type: "error";
  message: string;
}

let detectionWorker: Worker | null = null;
let dualActive = false;
let detectionProcessSize = 320;
let detectionRequestId = 0;
let lastAppliedDetection = 0;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;

// WebGL readback state: texImage2D(bitmap) + readPixels into ONE reused
// buffer. getImageData allocates ~1 MB of garbage per frame (tens of MB/s at
// camera rate), which degrades Safari over long runs; this path is
// steady-state zero-allocation. (readPixels from an FBO-attached texture
// returns rows in uploaded, i.e. top-down, order — verified.)
let gl: WebGLRenderingContext | null | undefined;
let glTex: WebGLTexture | null = null;
let glBuf: Uint8Array | null = null;
let glW = 0;
let glH = 0;

// WebGPU matcher state. `gpu` is undefined before the first attempt, null
// when unavailable (or after a failure), so the wasm path is the fallback.
let gpu: GpuMatcher | null | undefined;

/** Adapter from the tracking Engine to the shared GPU matcher. */
const engineSource: GpuFrameSource = {
  pendingAttempts: () => engine!.pending_attempts(),
  pendingDescriptors: () => engine!.pending_descriptors(),
  markerDescriptors: (i) => engine!.marker_descriptors(i),
  markerPositions: (i) => engine!.marker_positions(i),
  detectorParams: () => engine!.detector_params(),
};

function rgbaFromBitmapGL(bitmap: ImageBitmap, w: number, h: number): Uint8Array | null {
  if (gl === undefined) {
    try {
      gl = new OffscreenCanvas(1, 1).getContext("webgl", {
        antialias: false,
        depth: false,
        stencil: false,
      }) as WebGLRenderingContext | null;
      if (gl) {
        glTex = gl.createTexture();
        gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
        gl.bindTexture(gl.TEXTURE_2D, glTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      }
    } catch {
      gl = null;
    }
  }
  if (!gl || !glTex) return null;
  try {
    gl.bindTexture(gl.TEXTURE_2D, glTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, glTex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      gl = null;
      return null;
    }
    if (!glBuf || glW !== w || glH !== h) {
      glBuf = new Uint8Array(w * h * 4);
      glW = w;
      glH = h;
    }
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, glBuf);
    bitmap.close();
    return glBuf;
  } catch {
    gl = null; // fall back to the 2D path (bitmap still open)
    return null;
  }
}

/** Finish the pending half-frame: GPU matching when available, wasm CPU
 * matching as the fallback (the frame is still pending, so nothing is lost). */
async function finishFrame(): Promise<Float64Array> {
  const matcher = gpu;
  if (matcher) {
    try {
      const records = await matcher.match(engineSource);
      return engine!.process_end(records);
    } catch (e) {
      matcher.destroy();
      gpu = null;
      post({ type: "gpuFallback", message: e instanceof Error ? e.message : String(e) });
    }
  }
  return engine!.process_end_cpu();
}

function rgbaFromBitmap(bitmap: ImageBitmap, w: number, h: number): Uint8Array {
  const viaGl = rgbaFromBitmapGL(bitmap, w, h);
  if (viaGl) return viaGl;
  if (!canvas || canvas.width !== w || canvas.height !== h) {
    canvas = new OffscreenCanvas(w, h);
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  }
  if (!ctx) throw new Error("tracear worker: no 2d context");
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  return new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer);
}

/** Processed ROI dimensions: scale the crop to the full process long side. */
function roiOutDims(r: RoiRect, fullW: number, fullH: number): [number, number] {
  const rw = Math.max(1, r.width * fullW);
  const rh = Math.max(1, r.height * fullH);
  const target = Math.max(fullW, fullH);
  const scale = target / Math.max(rw, rh);
  return [Math.max(2, Math.round(rw * scale)), Math.max(2, Math.round(rh * scale))];
}

/** Enable/clear ROI. ROI uses the single-worker wasm path (no GPU/detector). */
function applyRoi(value: RoiRect | null) {
  if (!engine) {
    roi = value;
    return;
  }
  try {
    if (value) {
      engine.set_roi(value.x, value.y, value.width, value.height);
    } else {
      engine.clear_roi();
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
    return;
  }
  roi = value;
  if (value) {
    if (detectionWorker) {
      try {
        detectionWorker.terminate();
      } catch {
        /* already gone */
      }
      detectionWorker = null;
      dualActive = false;
      post({ type: "workerMode", mode: "single" });
    }
    if (gpu) {
      gpu.destroy();
      gpu = null;
      post({ type: "gpuFallback", message: "ROI digital zoom uses the single-worker wasm path" });
    }
  }
}

function disableDetectionWorker(message?: string) {
  if (detectionWorker) {
    try {
      detectionWorker.terminate();
    } catch {
      /* already gone */
    }
  }
  detectionWorker = null;
  dualActive = false;
  if (message) post({ type: "detectionFallback", message });
  post({ type: "workerMode", mode: "single" });
}

function startDetectionWorker(
  markers: ArrayBuffer[],
  maxProcessSize: number,
  preferGpu: boolean,
) {
  detectionProcessSize = Math.max(160, Math.min(1280, Math.round(maxProcessSize)));
  try {
    const worker = new Worker(new URL("./detect-worker.ts", import.meta.url), {
      type: "module",
    });
    detectionWorker = worker;
    worker.onmessage = (
      ev: MessageEvent<
        DetectReadyMessage | DetectResultMessage | DetectErrorMessage | DetectGpuFallbackMessage
      >,
    ) => {
      const msg = ev.data;
      if (msg.type === "ready") {
        dualActive = true;
        post({ type: "workerMode", mode: "dual" });
        post({ type: "backend", gpu: msg.gpu });
      } else if (msg.type === "gpuFallback") {
        post({ type: "gpuFallback", message: msg.message });
        post({ type: "backend", gpu: false });
      } else if (msg.type === "detections") {
        if (!dualActive || !engine) return;
        if (msg.requestId <= lastAppliedDetection) return;
        // A stale detection would teleport a target that has since moved.
        if (performance.now() - msg.timestamp > 300) return;
        lastAppliedDetection = msg.requestId;
        try {
          engine.apply_detections(
            msg.records,
            msg.width,
            msg.height,
            msg.frameWidth,
            msg.frameHeight,
            msg.timestamp,
          );
        } catch (e) {
          disableDetectionWorker(e instanceof Error ? e.message : String(e));
          return;
        }
        post({
          type: "detectionProcessed",
          ms: msg.ms,
          timestamp: msg.timestamp,
          requestId: msg.requestId,
          count: msg.records.length / 12,
        });
      } else if (msg.type === "error") {
        disableDetectionWorker(msg.message);
      }
    };
    worker.onerror = (e) => disableDetectionWorker(e.message || "detection worker failed");
    // The tracking engine already owns these buffers; the detector needs its
    // own copies (markers are small, one-time init cost).
    const copies = markers.map((b) => b.slice(0));
    const init: DetectInitMessage = {
      type: "init",
      markers: copies,
      maxProcessSize: detectionProcessSize,
      preferGpu,
    };
    worker.postMessage(init, copies);
  } catch (e) {
    disableDetectionWorker(e instanceof Error ? e.message : String(e));
  }
}

self.onmessage = async (
  ev: MessageEvent<InitMessage | FrameMessage | SetFocalRatioMessage | SetRoiMessage>,
) => {
  const msg = ev.data;
  let forwardFrame: VideoFrame | null = null;
  try {
    if (msg.type === "init") {
      await init();
      engine = new Engine();
      if (msg.maxTracked && msg.maxTracked > 0) {
        engine.set_max_tracked(msg.maxTracked);
      }
      if (msg.maxDetectPerFrame !== undefined) {
        engine.set_max_detect_per_frame(msg.maxDetectPerFrame);
      }
      if (msg.priorityAttempts !== undefined) {
        engine.set_priority_attempts(msg.priorityAttempts);
      }
      if (msg.focalRatio !== undefined) {
        if (Number.isFinite(msg.focalRatio) && msg.focalRatio > 0) {
          engine.set_focal_ratio(msg.focalRatio);
        } else {
          invalidFocalRatio();
        }
      }
      if (pendingFocal) {
        engine.set_focal_ratio(pendingFocal.ratio ?? 0);
        post({
          type: "focalRatio",
          ratio: pendingFocal.ratio,
          locked: pendingFocal.ratio !== null,
          requestId: pendingFocal.requestId,
        });
        pendingFocal = null;
      }
      // The detection worker owns detection; the tracking worker does not
      // need the GPU in dual mode (the detector can grow a GPU path later).
      if (msg.roi) {
        applyRoi(msg.roi);
      }
      if (msg.preferGpu !== false && !msg.dualWorker && !roi) {
        gpu = await GpuMatcher.create((message) => {
          if (gpu) gpu = null;
          post({ type: "gpuFallback", message });
        });
      }
      const markerSizes: [number, number][] = [];
      // A target file may hold one marker or a multi-marker pack; widths are
      // consumed in expanded-marker order across all targets.
      let widthCursor = 0;
      for (let i = 0; i < msg.markers.length; i++) {
        const widths = new Float64Array(
          msg.widths.slice(widthCursor).map((w) => w ?? 1.0),
        );
        const indices = engine.add_markers(new Uint8Array(msg.markers[i]), widths);
        widthCursor += indices.length;
        for (const idx of indices) {
          const size = engine.marker_size(idx);
          markerSizes.push([size[0], size[1]]);
        }
      }
      if (msg.dualWorker && !roi) {
        startDetectionWorker(msg.markers, msg.detectionProcessSize ?? 320, msg.preferGpu !== false);
      }
      post({
        type: "ready",
        markerSizes,
        gpu: gpu !== null && gpu !== undefined,
        dualWorker: msg.dualWorker === true && !roi,
      });
    } else if (msg.type === "setFocalRatio") {
      if (!engine) {
        pendingFocal = msg;
        return;
      }
      if (msg.ratio !== null && (!Number.isFinite(msg.ratio) || msg.ratio <= 0)) {
        invalidFocalRatio();
        return;
      }
      engine.set_focal_ratio(msg.ratio ?? 0);
      post({
        type: "focalRatio",
        ratio: msg.ratio,
        locked: msg.ratio !== null,
        requestId: msg.requestId,
      });
    } else if (msg.type === "setRoi") {
      applyRoi(msg.roi);
    } else if (msg.type === "frame") {
      if (!engine) {
        msg.videoFrame?.close();
        return;
      }
      const t0 = performance.now();
      let data: Float64Array;
      if (msg.videoFrame) {
        const frame = msg.videoFrame;
        const fmt = frame.format ?? "";
        const rect = frame.visibleRect ?? { x: 0, y: 0, width: frame.codedWidth, height: frame.codedHeight };
        // Camera VideoFrames can arrive in SENSOR orientation (landscape)
        // with rotation metadata the <video> element applies but copyTo does
        // not — feeding that here would squash the image and kill detection.
        // Any aspect mismatch with the target: use the bitmap path instead,
        // which draws the video element (rotation applied).
        const aspectOk =
          rect.width > 0 &&
          rect.height > 0 &&
          Math.abs(rect.width / rect.height - msg.width / msg.height) / (msg.width / msg.height) < 0.01;
        if (!(fmt.startsWith("I420") || fmt === "NV12") || !aspectOk) {
          frame.close();
          post({ type: "fallback" });
          return;
        }
        // The detector needs its own reference to the same frame; clone is a
        // cheap reference (the pixels stay shared). It is transferred to the
        // detector after the tracking half consumes the original.
        if (dualActive && msg.requestId === undefined) {
          try {
            forwardFrame = frame.clone();
          } catch {
            forwardFrame = null; // fall back to in-worker detection
          }
        }
        const size = frame.allocationSize({ rect });
        const buf = new Uint8Array(size);
        const layout = await frame.copyTo(buf, { rect });
        frame.close();
        const y = buf.subarray(layout[0].offset);
        if (forwardFrame) {
          data = engine.process_tracking_yplane(
            y,
            layout[0].stride,
            rect.width,
            rect.height,
            msg.width,
            msg.height,
            msg.timestamp,
          );
          const attempts = engine.last_detect_indices();
          if (attempts.length && detectionWorker) {
            const scale = Math.min(1, detectionProcessSize / Math.max(msg.width, msg.height));
            const detW = Math.max(2, Math.round(msg.width * scale));
            const detH = Math.max(2, Math.round(msg.height * scale));
            const requestId = ++detectionRequestId;
            const detectMsg: DetectFrameMessage = {
              type: "detect",
              videoFrame: forwardFrame,
              outWidth: detW,
              outHeight: detH,
              frameWidth: msg.width,
              frameHeight: msg.height,
              timestamp: msg.timestamp,
              requestId,
              attempts: Uint32Array.from(attempts),
            };
            detectionWorker.postMessage(detectMsg, [forwardFrame]);
            forwardFrame = null;
          }
        } else if (roi) {
          const [rw, rh] = roiOutDims(roi, msg.width, msg.height);
          data = engine.process_roi_yplane(
            y,
            layout[0].stride,
            rect.width,
            rect.height,
            msg.width,
            msg.height,
            rw,
            rh,
            msg.timestamp,
          );
        } else if (gpu) {
          engine.process_begin_yplane(
            y,
            layout[0].stride,
            rect.width,
            rect.height,
            msg.width,
            msg.height,
            msg.timestamp,
          );
          data = await finishFrame();
        } else {
          data = engine.process_yplane(
            y,
            layout[0].stride,
            rect.width,
            rect.height,
            msg.width,
            msg.height,
            msg.timestamp,
          );
        }
        if (forwardFrame) {
          forwardFrame.close();
          forwardFrame = null;
        }
      } else {
        const px = msg.bitmap ? rgbaFromBitmap(msg.bitmap, msg.width, msg.height) : new Uint8Array(msg.buf!);
        // Live frames run the stateful detect<->track pipeline; one-shot
        // requests (detectImage) must not disturb tracking state.
        if (msg.requestId === undefined && dualActive) {
          data = engine.process_tracking_rgba(px, msg.width, msg.height, msg.timestamp);
          const attempts = engine.last_detect_indices();
          if (attempts.length && detectionWorker) {
            const scale = Math.min(1, detectionProcessSize / Math.max(msg.width, msg.height));
            const detW = Math.max(2, Math.round(msg.width * scale));
            const detH = Math.max(2, Math.round(msg.height * scale));
            const requestId = ++detectionRequestId;
            const copy = px.slice();
            const detectMsg: DetectFrameMessage = {
              type: "detect",
              buf: copy.buffer,
              width: msg.width,
              height: msg.height,
              outWidth: detW,
              outHeight: detH,
              frameWidth: msg.width,
              frameHeight: msg.height,
              timestamp: msg.timestamp,
              requestId,
              attempts: Uint32Array.from(attempts),
            };
            detectionWorker.postMessage(detectMsg, [copy.buffer]);
          }
        } else if (msg.requestId !== undefined) {
          if (roi) {
            const [rw, rh] = roiOutDims(roi, msg.width, msg.height);
            data = engine.detect_roi_rgba(
              px,
              msg.width,
              msg.height,
              msg.width,
              msg.height,
              rw,
              rh,
            );
          } else {
            data = engine.detect_rgba(px, msg.width, msg.height);
          }
        } else if (roi) {
          const [rw, rh] = roiOutDims(roi, msg.width, msg.height);
          data = engine.process_roi_rgba(
            px,
            msg.width,
            msg.height,
            msg.width,
            msg.height,
            rw,
            rh,
            msg.timestamp,
          );
        } else if (gpu) {
          engine.process_begin_rgba(px, msg.width, msg.height, msg.timestamp);
          data = await finishFrame();
        } else {
          data = engine.process_rgba(px, msg.width, msg.height, msg.timestamp);
        }
      }
      const ms = performance.now() - t0;
      post(
        {
          type: "result",
          data,
          ms,
          timestamp: msg.timestamp,
          width: msg.width,
          height: msg.height,
          requestId: msg.requestId,
        },
        [data.buffer],
      );
    }
  } catch (e) {
    const frameMsg = msg as FrameMessage;
    if (forwardFrame) {
      try {
        forwardFrame.close();
      } catch {
        /* already closed */
      }
    }
    if (frameMsg.videoFrame) {
      // copyTo/allocationSize not usable here — degrade to the bitmap path.
      try {
        frameMsg.videoFrame.close();
      } catch {
        /* already closed */
      }
      post({ type: "fallback" });
    } else {
      post({
        type: "error",
        message: e instanceof Error ? e.message : String(e),
        ...(msg.type === "init" ? { code: "WORKER_INIT_FAILED" as const } : {}),
      });
    }
  }
};
