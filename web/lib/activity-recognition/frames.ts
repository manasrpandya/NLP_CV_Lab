import { clipLimit, frameCount } from "./types";

export type Frame = { time: number; image: Blob };

function videoEvent(video: HTMLVideoElement, event: "loadedmetadata" | "seeked", signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const clear = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      video.removeEventListener(event, success);
      video.removeEventListener("error", failure);
    };
    const success = () => { clear(); resolve(); };
    const failure = () => { clear(); reject(new Error("this clip couldn’t be opened. try a short MP4.")); };
    const abort = () => { clear(); reject(signal.reason); };
    const timer = setTimeout(failure, 15000);
    signal.addEventListener("abort", abort);
    video.addEventListener(event, success);
    video.addEventListener("error", failure);
    if (signal.aborted) abort();
  });
}

export async function sampleFrames(url: string, signal: AbortSignal, onFrame: (done: number) => void) {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  try {
    const loaded = videoEvent(video, "loadedmetadata", signal);
    video.src = url;
    await loaded;

    const duration = video.duration;
    if (!Number.isFinite(duration) || duration <= 0 || duration > clipLimit) {
      throw new Error(`choose a clip up to ${clipLimit} seconds long.`);
    }
    if (!video.videoWidth || !video.videoHeight) throw new Error("this file has no video track.");

    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 768 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("this browser couldn’t open the video frames.");

    const frames: Frame[] = [];
    for (let i = 0; i < frameCount; i++) {
      signal.throwIfAborted();
      const time = duration * (i + 0.5) / frameCount;
      const seek = videoEvent(video, "seeked", signal);
      video.currentTime = time;
      await seek;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve));
      if (!image) throw new Error("this browser couldn’t read a frame from the video.");
      frames.push({ time, image });
      onFrame(frames.length);
    }
    return frames;
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}
