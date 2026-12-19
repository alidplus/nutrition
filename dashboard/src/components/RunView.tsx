import { useQuery } from "@tanstack/react-query";
import { fetchEvents, fetchMetrics, fetchPredictions, formatEta } from "../api";
import type { Job } from "../types";
import { Chart, type Series } from "./Chart";

export function RunView({ job }: { job: Job | null }) {
  const id = job?.id ?? "";
  const metrics = useQuery({
    queryKey: ["metrics", id],
    queryFn: () => fetchMetrics(id),
    enabled: Boolean(job),
    refetchInterval: job?.status === "running" ? 1000 : false,
  });
  const predictions = useQuery({
    queryKey: ["predictions", id],
    queryFn: () => fetchPredictions(id),
    enabled: Boolean(job),
    refetchInterval: job?.status === "running" ? 2000 : false,
  });
  const events = useQuery({
    queryKey: ["events", id],
    queryFn: () => fetchEvents(id),
    enabled: Boolean(job),
    refetchInterval: job?.status === "running" || job?.status === "failed" ? 2000 : false,
  });

  if (!job) {
    return <p className="empty">Select a job to see its steps, curves and previews.</p>;
  }

  const traceback = [...(events.data ?? [])].reverse().find((event) => event.kind === "traceback");

  const train = (metrics.data ?? []).filter((point) => point.split === "train");
  const loss: Series = {
    name: "loss",
    color: "var(--chart-loss)",
    unit: "",
    points: train.filter((point) => point.name === "loss").map((point) => ({ x: point.step, y: point.value })),
  };
  const mae: Series = {
    name: "volume error",
    color: "var(--chart-mae)",
    unit: "mL",
    points: train.filter((point) => point.name === "mae_ml").map((point) => ({ x: point.step, y: point.value })),
  };
  return (
    <div>
      {(job.error || traceback) && (
        <div className="error-callout" role="alert">
          <strong>Last error</strong>
          {job.error && <p>{job.error}</p>}
          {traceback && (
            <details>
              <summary>Traceback</summary>
              <pre>{traceback.message}</pre>
            </details>
          )}
        </div>
      )}
      <p className="note">{job.progress_note}</p>
      <div className="bar" aria-label="Share of planned optimizer steps">
        <span style={{ width: `${Math.round(job.pct_complete * 100)}%` }} />
      </div>
      <dl className="facts">
        <div>
          <dt>Planned steps</dt>
          <dd>{Math.round(job.pct_complete * 100)}%</dd>
        </div>
        <div>
          <dt>Epoch</dt>
          <dd>
            {job.epoch} / {job.epochs_planned || "—"}
          </dd>
        </div>
        <div>
          <dt>Step</dt>
          <dd>
            {job.step} / {job.steps_planned || "—"}
          </dd>
        </div>
        <div>
          <dt>Examples seen</dt>
          <dd>{job.samples_seen}</dd>
        </div>
        <div>
          <dt>Dishes this epoch</dt>
          <dd>
            {job.unique_dishes_seen} / {job.unique_dishes_total || "—"}
          </dd>
        </div>
        <div>
          <dt>ETA</dt>
          <dd>{formatEta(job.eta_sec)}</dd>
        </div>
      </dl>
      <div className="charts">
        <Chart series={[loss]} xLabel="optimizer step" />
        {mae.points.length > 0 && <Chart series={[mae]} xLabel="optimizer step" />}
      </div>
      <div className="previews">
        {(predictions.data ?? []).map((item) => (
          <figure className="card" key={item.id}>
            <div className="frame">
              {item.image_url && <img src={item.image_url} alt="" />}
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                <ellipse
                  cx={item.overlay.plate.cx * 100}
                  cy={item.overlay.plate.cy * 100}
                  rx={item.overlay.plate.rx * 100}
                  ry={item.overlay.plate.ry * 100}
                  fill="none"
                  stroke="#f6f0e6"
                  strokeWidth="1.2"
                />
                <ellipse
                  cx={item.overlay.food.cx * 100}
                  cy={item.overlay.food.cy * 100}
                  rx={item.overlay.food.rx * 100}
                  ry={item.overlay.food.ry * 100}
                  fill="#e4a45c"
                  opacity="0.35"
                />
              </svg>
            </div>
            <figcaption>
              <div>
                {item.food_class}
                {item.simulated ? " · SIMULATED" : ""}
              </div>
              <div className="nums">
                pred {item.pred_volume_ml.toFixed(0)} mL · true {item.gt_volume_ml.toFixed(0)} mL · {item.n_views} view
                {item.n_views === 1 ? "" : "s"}
              </div>
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
