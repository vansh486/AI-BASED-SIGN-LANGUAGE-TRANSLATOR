import { useCallback, useEffect, useRef, useState } from "react";
import {
  getApiBaseUrl,
  getHealth,
  getModelInfo,
  predictVideo,
  type ModelInfo,
  type VideoPrediction,
} from "./api";

type ApiStatus = "checking" | "online" | "offline";
type RecognitionModel = "custom" | "include50";

function Icon({ name, size = 20 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };
  switch (name) {
    case "sign":
      return <svg {...common}><path d="M8 11V5a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-5a1.5 1.5 0 0 1 3 0v6-3a1.5 1.5 0 0 1 3 0v7c0 4-2.6 7-6.5 7h-1c-2.5 0-3.8-.9-5.3-2.7L4 15a1.7 1.7 0 0 1 2.5-2.2L9 15" /></svg>;
    case "camera":
      return <svg {...common}><path d="m15 10 5-3v10l-5-3" /><rect x="3" y="6" width="12" height="12" rx="2" /></svg>;
    case "upload":
      return <svg {...common}><path d="M12 16V4m-5 5 5-5 5 5M4 20h16" /></svg>;
    case "sound":
      return <svg {...common}><path d="M11 5 6 9H3v6h3l5 4V5Z" /><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13" /></svg>;
    case "play":
      return <svg {...common} fill="currentColor" stroke="none"><path d="m8 5 11 7-11 7V5Z" /></svg>;
    case "stop":
      return <svg {...common} fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="2" /></svg>;
    case "close":
      return <svg {...common}><path d="m18 6-12 12M6 6l12 12" /></svg>;
    case "spark":
      return <svg {...common}><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z" /></svg>;
    case "check":
      return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>;
    default:
      return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 8v4m0 4h.01" /></svg>;
  }
}

function formatName(name: string): string {
  return name.replaceAll("_", " ");
}

function formatConfidence(confidence: number): string {
  return `${(confidence * 100).toFixed(1)}%`;
}

export default function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [cameraError, setCameraError] = useState("");
  const [recognitionError, setRecognitionError] = useState("");
  const [isCameraOn, setIsCameraOn] = useState(false);
  const [isStartingCamera, setIsStartingCamera] = useState(false);
  const [isCapturing, setIsCapturing] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [streamMessage, setStreamMessage] = useState("");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [uploadModel, setUploadModel] = useState<RecognitionModel>("custom");
  const [mirrorVideo, setMirrorVideo] = useState(false);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState("");
  const [videoResult, setVideoResult] = useState<VideoPrediction | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const captureTimerRef = useRef<number | null>(null);

  const checkBackend = useCallback(async () => {
    setApiStatus("checking");
    try {
      const [health, model] = await Promise.all([getHealth(), getModelInfo()]);
      if (health.status !== "ok") throw new Error("Backend is not healthy.");
      setModelInfo(model);
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
      setModelInfo(null);
    }
  }, []);

  useEffect(() => {
    void checkBackend();
    const intervalId = window.setInterval(() => void checkBackend(), 30_000);
    return () => window.clearInterval(intervalId);
  }, [checkBackend]);

  useEffect(() => {
    if (!videoFile) {
      setVideoPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(videoFile);
    setVideoPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [videoFile]);

  useEffect(() => {
    if (uploadModel === "include50" && modelInfo?.models?.include50?.available === false) {
      setUploadModel("custom");
    }
  }, [modelInfo, uploadModel]);

  const stopCamera = useCallback(() => {
    if (captureTimerRef.current !== null) {
      window.clearTimeout(captureTimerRef.current);
      captureTimerRef.current = null;
    }
    if (recorderRef.current?.state !== "inactive") recorderRef.current?.stop();
    recorderRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setIsCameraOn(false);
    setIsStartingCamera(false);
    setIsCapturing(false);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const startCamera = async () => {
    setCameraError("");
    setRecognitionError("");
    setIsStartingCamera(true);
    setStreamMessage("Opening camera...");
    if (apiStatus !== "online") {
      setRecognitionError("Start the backend API before using live recognition.");
      setIsStartingCamera(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsCameraOn(true);
      setStreamMessage("Camera ready. Capture one clear sign for 3 seconds.");
    } catch (error) {
      stopCamera();
      setCameraError(error instanceof DOMException && error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access and try again."
        : "Could not start the camera. Check that another app is not using it.");
    } finally {
      setIsStartingCamera(false);
    }
  };

  const captureSign = () => {
    const stream = streamRef.current;
    if (!stream || !isCameraOn) {
      setRecognitionError("Start the camera before capturing a sign.");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      setRecognitionError("This browser cannot record a camera clip. Use Chrome or Edge.");
      return;
    }

    const mimeType = ["video/webm;codecs=vp8", "video/webm", "video/mp4"]
      .find((candidate) => MediaRecorder.isTypeSupported(candidate));
    let recorder: MediaRecorder;
    try {
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    } catch (error) {
      setRecognitionError(error instanceof Error ? error.message : "Could not start recording.");
      return;
    }

    const chunks: Blob[] = [];
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    recorder.onerror = () => {
      setIsCapturing(false);
      setRecognitionError("Camera recording failed. Please try again.");
    };
    recorder.onstop = () => {
      if (recorderRef.current === recorder) recorderRef.current = null;
      const clip = new Blob(chunks, { type: recorder.mimeType || mimeType || "video/webm" });
      if (!clip.size) {
        setIsCapturing(false);
        setRecognitionError("The camera did not produce a usable clip.");
        return;
      }
      const extension = clip.type.includes("mp4") ? "mp4" : "webm";
      const file = new File([clip], `live-sign-${Date.now()}.${extension}`, { type: clip.type });
      setIsAnalyzing(true);
      setStreamMessage("Analyzing the sign...");
      void predictVideo(file, "custom")
        .then((result) => {
          setVideoResult(result);
          setStreamMessage("Analysis complete. Capture another sign when ready.");
        })
        .catch((error: unknown) => {
          setRecognitionError(error instanceof Error ? error.message : "Could not analyze the clip.");
          setStreamMessage("The clip could not be analyzed.");
        })
        .finally(() => {
          setIsCapturing(false);
          setIsAnalyzing(false);
        });
    };

    setRecognitionError("");
    setVideoResult(null);
    setIsCapturing(true);
    setStreamMessage("Recording 3 seconds. Perform one sign and keep your hands visible.");
    try {
      recorder.start(250);
      captureTimerRef.current = window.setTimeout(() => {
        captureTimerRef.current = null;
        if (recorder.state === "recording") recorder.stop();
      }, 3000);
    } catch (error) {
      recorderRef.current = null;
      setIsCapturing(false);
      setRecognitionError(error instanceof Error ? error.message : "Could not start recording.");
    }
  };

  const chooseVideo = (file: File | null) => {
    if (file && file.size > 25 * 1024 * 1024) {
      setRecognitionError("Choose a video smaller than 25 MB.");
      return;
    }
    setVideoFile(file);
    setVideoResult(null);
    setRecognitionError("");
  };

  const analyzeVideo = async () => {
    if (!videoFile) return;
    setIsAnalyzing(true);
    setRecognitionError("");
    setVideoResult(null);
    try {
      setVideoResult(await predictVideo(videoFile, uploadModel, mirrorVideo));
    } catch (error) {
      setRecognitionError(error instanceof Error ? error.message : "Video prediction failed.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const speakText = (text: string) => {
    if (!("speechSynthesis" in window)) {
      setRecognitionError("Speech playback is not supported in this browser.");
      return;
    }
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  };

  const resultText = videoResult?.recognized === false
    ? "No clear sign detected"
    : formatName(videoResult?.gloss || "—");
  const confidence = videoResult?.confidence;
  const supportedLabels = modelInfo?.supported_labels || modelInfo?.labels || [];
  const customAvailable = modelInfo?.models?.custom?.available !== false;
  const include50Available = modelInfo?.models?.include50?.available !== false;

  return (
    <div className="app-shell sign-only">
      <aside className="sidebar">
        <a className="brand" href="#" aria-label="Signa home">
          <span className="brand-mark"><Icon name="sign" size={23} /></span>
          <span className="brand-name">signa<span>.</span></span>
        </a>
        <div className="side-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <button className="nav-item active" aria-current="page">
            <Icon name="sign" /><span>Sign to text</span>
          </button>
        </nav>
        <div className="sidebar-spacer" />
        <div className="connection-card">
          <div className="connection-top">
            <span className={`status-dot ${apiStatus}`} />
            <span>{apiStatus === "online" ? "Backend connected" : apiStatus === "checking" ? "Checking backend" : "Backend offline"}</span>
          </div>
          <div className="connection-url">{getApiBaseUrl()}</div>
          <button className="text-button" onClick={() => void checkBackend()}>Check connection →</button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Sign to text</div>
        </header>

        <div className="page-wrap">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><Icon name="spark" size={15} /> SIGN LANGUAGE RECOGNITION</div>
              <h1>Turn signs into text.</h1>
              <p className="page-subtitle">Use your camera or upload a sign video. The selected model identifies one isolated sign.</p>
            </div>
            <div className="today-pill"><span className="today-icon">✳</span> ISL · Indian Sign Language</div>
          </section>

          <div className={`backend-banner ${apiStatus}`} role="status" aria-live="polite">
            <span className={`status-dot ${apiStatus}`} />
            <div>
              <strong>{apiStatus === "online" ? "Recognition service ready" : apiStatus === "checking" ? "Checking recognition service" : "Backend not connected"}</strong>
              <span>{apiStatus === "online" ? "Live camera and video recognition are available." : "Start the FastAPI backend to enable recognition."}</span>
            </div>
            {apiStatus !== "online" && <button className="text-button" onClick={() => void checkBackend()} disabled={apiStatus === "checking"}>Retry connection</button>}
          </div>

          <div className="workspace-grid">
            <section className="panel camera-panel">
              <div className="panel-heading">
                <div><div className="section-kicker">01 / INPUT</div><h2>Show your sign</h2></div>
                <div className={`live-badge ${isCameraOn ? "recording" : ""}`}><span /> {isCameraOn ? "CAMERA LIVE" : "CAMERA OFF"}</div>
              </div>

              <div className={`camera-stage ${isCameraOn ? "camera-active" : ""}`}>
                <video ref={videoRef} className="camera-video" muted playsInline />
                {!isCameraOn && (
                  <div className="camera-placeholder">
                    <div className="camera-illustration"><div className="camera-ring"><Icon name="camera" size={31} /></div></div>
                    <strong>Start your camera</strong>
                    <span>Position your hands clearly in the frame</span>
                  </div>
                )}
                {isCameraOn && <div className="camera-overlay"><span><i /> LIVE</span></div>}
              </div>

              <div className="capture-checklist">
                <span><b>01</b> Keep shoulders and hands visible</span>
                <span><b>02</b> Perform one sign</span>
                <span><b>03</b> Hold it for 3 seconds</span>
              </div>
              {streamMessage && <p className="stream-feedback" role="status">{streamMessage}</p>}
              {cameraError && <p className="inline-error">{cameraError}</p>}
              {recognitionError && <p className="inline-error">{recognitionError}</p>}

              <div className="camera-actions">
                <button className={isCameraOn ? "button button-stop" : "button button-primary"}
                  onClick={() => (isCameraOn ? stopCamera() : void startCamera())}
                  disabled={isStartingCamera || (!isCameraOn && apiStatus !== "online")}>
                  <Icon name={isCameraOn ? "stop" : "play"} size={17} />
                  {isStartingCamera ? "Starting..." : isCameraOn ? "Stop camera" : "Start camera"}
                </button>
                {isCameraOn && (
                  <button className="button button-primary" onClick={captureSign} disabled={isCapturing || isAnalyzing}>
                    {isCapturing ? "Recording..." : isAnalyzing ? "Analyzing..." : "Capture sign"}
                  </button>
                )}
              </div>

              <div className="panel-divider" />
              <div className="upload-row">
                <div className="upload-copy">
                  <span className="upload-icon"><Icon name="upload" size={17} /></span>
                  <div><strong>Upload a recorded clip</strong><span>MP4, MOV or WebM · up to 25 MB</span></div>
                </div>
                <label className="button button-outline file-button">
                  {videoFile ? "Change video" : "Choose video"}
                  <input type="file" accept="video/mp4,video/quicktime,video/webm"
                    onChange={(event) => { chooseVideo(event.target.files?.[0] ?? null); event.currentTarget.value = ""; }} />
                </label>
              </div>

              {videoFile && (
                <div className="clip-preview">
                  <video src={videoPreviewUrl} controls playsInline />
                  <div className="selected-file">
                    <span>{videoFile.name} · {(videoFile.size / 1048576).toFixed(1)} MB</span>
                    <button aria-label="Remove video" onClick={() => chooseVideo(null)}><Icon name="close" size={15} /></button>
                    <button className="button button-small" onClick={() => void analyzeVideo()} disabled={isAnalyzing || apiStatus !== "online"}>
                      {isAnalyzing ? "Analyzing..." : "Analyze video"}
                    </button>
                  </div>
                  <div className="upload-model-row">
                    <label htmlFor="upload-model">Recognition model</label>
                    <select id="upload-model" value={uploadModel} onChange={(event) => setUploadModel(event.target.value === "include50" ? "include50" : "custom")}>
                      <option value="custom" disabled={!customAvailable}>Custom · 5 signs</option>
                      <option value="include50" disabled={!include50Available}>INCLUDE-50 · 50 signs</option>
                    </select>
                  </div>
                  <label className="mirror-video-option">
                    <input type="checkbox" checked={mirrorVideo} onChange={(event) => setMirrorVideo(event.target.checked)} />
                    <span>Flip the video horizontally if it is mirrored</span>
                  </label>
                </div>
              )}
            </section>

            <section className="panel result-panel">
              <div className="panel-heading">
                <div><div className="section-kicker">02 / OUTPUT</div><h2>Recognized sign</h2></div>
                <span className="result-spark"><Icon name="spark" size={18} /></span>
              </div>
              <div className="result-content">
                <div className="result-label">TEXT RESULT</div>
                <div className={`prediction-word ${videoResult ? "" : "muted"}`}>{resultText}</div>
                <div className="confidence-line"><span>Prediction confidence</span><strong>{confidence !== undefined ? formatConfidence(confidence) : "—"}</strong></div>
                <div className="confidence-track"><span style={{ width: `${confidence === undefined ? 0 : Math.max(0, Math.min(100, confidence * 100))}%` }} /></div>
                {videoResult?.recognized === false && videoResult.message && <p className="recognition-hint">{videoResult.message}</p>}
                {videoResult?.top_predictions && videoResult.top_predictions.length > 1 && (
                  <div className="alternative-predictions">
                    <span>OTHER POSSIBILITIES</span>
                    <div>{videoResult.top_predictions.slice(1).map((item) =>
                      <span className="alternative-chip" key={item.gloss}>{formatName(item.gloss)} <small>{formatConfidence(item.confidence)}</small></span>
                    )}</div>
                  </div>
                )}
                <div className="translation-card">
                  <div className="translation-title"><span>ENGLISH TEXT</span></div>
                  <p>{videoResult?.english_text || "Recognized text will appear here."}</p>
                  <button className="speak-button" onClick={() => videoResult?.english_text && speakText(videoResult.english_text)} disabled={!videoResult?.english_text}>
                    <Icon name="sound" size={16} /> Speak text
                  </button>
                </div>
              </div>
              {videoResult?.model_name && <div className="result-footnote">{videoResult.model_name}{videoResult.mirror_horizontal ? " · horizontally mirrored" : ""}</div>}
            </section>

            <section className="panel process-panel">
              <div className="panel-heading compact-heading"><div><div className="section-kicker">THE PROCESS</div><h2>From movement to text</h2></div></div>
              <div className="pipeline">
                {[["01", "Camera", "Video input"], ["02", "MediaPipe", "Hand landmarks"], ["03", "ST-GCN", "Sign recognition"], ["04", "English", "Text output"]].map(([number, title, caption]) =>
                  <div className="pipeline-step" key={number}>
                    <span className="step-number step-ready">{number}</span>
                    <div><strong>{title}</strong><span>{caption}</span></div>
                  </div>
                )}
              </div>
            </section>

            <section className="panel model-panel">
              <div className="section-kicker">MODEL STATUS</div>
              <div className="model-status-row"><span className={`model-status-dot ${apiStatus === "online" ? "ready" : ""}`} /><strong>{apiStatus === "online" ? "Recognition ready" : "Waiting for backend"}</strong></div>
              {supportedLabels.length > 0 && (
                <div className="label-chips">{supportedLabels.slice(0, 10).map((label) => <span key={label}>{formatName(label)}</span>)}{supportedLabels.length > 10 && <span>+{supportedLabels.length - 10}</span>}</div>
              )}
            </section>
          </div>

        </div>
      </main>
    </div>
  );
}
