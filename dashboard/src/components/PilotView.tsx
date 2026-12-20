import { useEffect, useState } from "react";

type PilotHealth = {
  ok: boolean;
  device: string;
  max_views: number;
  seg_checkpoint: string;
  volume_checkpoint: string;
  seg_checkpoint_present: boolean;
  volume_checkpoint_present: boolean;
};

type PilotViewRow = {
  filename: string;
  food_class: string;
  plate_type: string;
  overlay_png_base64: string;
};

type PilotResult = {
  food_class: string;
  plate_type: string;
  food_confidence: number | null;
  plate_confidence: number | null;
  visual_volume_ml: number;
  real_volume_ml: number | null;
  real_volume_note: string;
  n_views: number;
  inference_ms: number;
  checkpoints: { stage1: string; stage2: string };
  views: PilotViewRow[];
};

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    if (body.detail) return body.detail;
  } catch {
    /* the body was not JSON */
  }
  return response.statusText;
}

export function PilotView() {
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<PilotHealth | null>(null);
  const [result, setResult] = useState<PilotResult | null>(null);

  async function refreshHealth() {
    try {
      const response = await fetch("/pilot-api/health");
      if (!response.ok) throw new Error(await readError(response));
      setHealth((await response.json()) as PilotHealth);
    } catch {
      setHealth(null);
    }
  }

  useEffect(() => {
    void refreshHealth();
  }, []);

  async function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setResult(null);
    if (!files.length) {
      setError("Choose one or more photos of the same dish.");
      return;
    }
    if (files.length > 4) {
      setError("Too many views: the model accepts at most 4 photos.");
      return;
    }
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    setBusy(true);
    try {
      await refreshHealth();
      const response = await fetch("/pilot-api/predict", { method: "POST", body });
      if (!response.ok) throw new Error(await readError(response));
      setResult((await response.json()) as PilotResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed. Start the pilot API on port 8766.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="layout">
      <section className="panel">
        <div className="panel-head">
          <h2>Pilot photos</h2>
        </div>
        <div className="panel-body">
          <p className="note">
            Testing only. Upload 1 to 4 photos of the same dish. Start the pilot API with{" "}
            <code>scripts/dev_pilot.sh</code> (port 8766). This tab does not start training.
          </p>
          {health && (
            <p className="note">
              Device {health.device}. Stage 1 {health.seg_checkpoint_present ? "ready" : "checkpoint missing"}. Stage 2{" "}
              {health.volume_checkpoint_present ? "ready" : "checkpoint missing"}.
            </p>
          )}
          {!health && <p className="note">The pilot API on port 8766 is not reachable. Start it with scripts/dev_pilot.sh.</p>}
          <form className="form" onSubmit={onSubmit}>
            <label>
              Photos
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                multiple
                onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
              />
            </label>
            <button className="btn primary" type="submit" disabled={busy}>
              {busy ? "Predicting…" : "Predict volume"}
            </button>
          </form>
          {error && <p className="error">{error}</p>}
        </div>
      </section>
      <section className="panel">
        <div className="panel-head">
          <h2>Result</h2>
        </div>
        <div className="panel-body">
          {!result && <p className="empty">The food class, plate type, visual volume and mask overlays appear here.</p>}
          {result && (
            <>
              <dl className="facts">
                <div>
                  <dt>Food</dt>
                  <dd>
                    {result.food_class}
                    {result.food_confidence != null ? ` · ${result.food_confidence.toFixed(2)}` : ""}
                  </dd>
                </div>
                <div>
                  <dt>Plate</dt>
                  <dd>
                    {result.plate_type}
                    {result.plate_confidence != null ? ` · ${result.plate_confidence.toFixed(2)}` : ""}
                  </dd>
                </div>
                <div>
                  <dt>Visual volume (vol1)</dt>
                  <dd>{result.visual_volume_ml.toFixed(1)} mL</dd>
                </div>
                <div>
                  <dt>Real volume (vol3)</dt>
                  <dd>not computed</dd>
                </div>
                <div>
                  <dt>Views used</dt>
                  <dd>{result.n_views}</dd>
                </div>
                <div>
                  <dt>Inference time</dt>
                  <dd>{result.inference_ms.toFixed(0)} ms</dd>
                </div>
              </dl>
              <p className="note">{result.real_volume_note}</p>
              <p className="note">
                Stage 1 {result.checkpoints.stage1}
                <br />
                Stage 2 {result.checkpoints.stage2}
              </p>
              <div className="previews">
                {result.views.map((view) => (
                  <figure className="card" key={view.filename}>
                    <div className="frame">
                      <img alt={`Mask overlay for ${view.filename}`} src={`data:image/png;base64,${view.overlay_png_base64}`} />
                    </div>
                    <figcaption>
                      {view.filename} · {view.food_class} · {view.plate_type}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
