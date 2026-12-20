import { Switch } from "@headlessui/react";
import { Tab, TabGroup, TabList, TabPanel, TabPanels } from "@headlessui/react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { cancelLabel, createJob, fetchGpu, fetchJobs, pauseLabel, postAction, type JobAction } from "./api";
import { HistoryView } from "./components/HistoryView";
import { NewJobDialog } from "./components/NewJobDialog";
import { PilotView } from "./components/PilotView";
import { QueueBoard } from "./components/QueueBoard";
import { RunView } from "./components/RunView";
import type { GpuReading, Job, JobDraft } from "./types";

function useTheme() {
  const [light, setLight] = useState(document.documentElement.dataset.theme === "light");
  function toggle(next: boolean) {
    setLight(next);
    document.documentElement.dataset.theme = next ? "light" : "dark";
    localStorage.setItem("nutrition-theme", next ? "light" : "dark");
  }
  return { light, toggle };
}

function GpuStatus({ reading }: { reading: GpuReading | undefined }) {
  if (!reading || !reading.available) {
    return <div className="gpu down">GPU reading unavailable{reading?.reason ? ` · ${reading.reason}` : ""}</div>;
  }
  return (
    <div className="gpu">
      <strong>{reading.name}</strong>
      {" · "}
      {reading.utilization_pct ?? "—"}%
      {" · "}
      {reading.memory_used_mib ?? "—"}/{reading.memory_total_mib ?? "—"} MiB
      {" · "}
      {reading.temperature_c ?? "—"}°C
    </div>
  );
}

export function App() {
  const theme = useTheme();
  const client = useQueryClient();
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: fetchJobs });
  const gpu = useQuery({ queryKey: ["gpu"], queryFn: fetchGpu, refetchInterval: 4000 });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dialog, setDialog] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pending, setPending] = useState<{ id: string; action: JobAction } | null>(null);

  useEffect(() => {
    const source = new EventSource("/api/stream");
    source.onmessage = (event) => {
      const data = JSON.parse(event.data) as { jobs: Job[]; gpu: GpuReading };
      client.setQueryData(["jobs"], data.jobs);
      client.setQueryData(["gpu"], data.gpu);
    };
    return () => source.close();
  }, [client]);

  const list = jobs.data ?? [];
  const selected = list.find((job) => job.id === selectedId) ?? list.find((job) => job.status === "running") ?? list[0] ?? null;
  const showSim = Boolean(selected?.simulated);
  const pausePending = Boolean(selected && pending?.id === selected.id && pending.action === "pause");
  const cancelPending = Boolean(selected && pending?.id === selected.id && pending.action === "cancel");
  const retryPending = Boolean(selected && pending?.id === selected.id && pending.action === "retry");
  const pausing = Boolean(selected && selected.status === "running" && (selected.pause_requested || pausePending));
  const cancelling = Boolean(selected && selected.status === "running" && (selected.cancel_requested || cancelPending));

  async function onCreate(draft: JobDraft) {
    const job = await createJob(draft);
    await client.invalidateQueries({ queryKey: ["jobs"] });
    setSelectedId(job.id);
  }

  async function onAction(id: string, action: JobAction, body?: object) {
    setActionError(null);
    setPending({ id, action });
    try {
      await postAction(id, action, body);
      await client.invalidateQueries({ queryKey: ["jobs"] });
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "The queue refused that action.");
    } finally {
      setPending(null);
    }
  }

  return (
    <div className="app">
      <header className="mast">
        <div>
          <h1>Training queue</h1>
          <p className="lede">One job uses the GPU. The bar is the share of planned optimizer steps, counted again each epoch.</p>
        </div>
        <div className="mast-tools">
          <GpuStatus reading={gpu.data} />
          <Switch checked={theme.light} onChange={theme.toggle} className="switch">
            <span className="switch-track" aria-hidden="true">
              <span className="switch-thumb" />
            </span>
            <span className="switch-label">{theme.light ? "Light" : "Dark"}</span>
          </Switch>
        </div>
      </header>

      {showSim && (
        <div className="banner" role="status">
          <strong>SIMULATED</strong>
          <p>These curves and plate drawings are generated for the demo. They are not measurements.</p>
        </div>
      )}

      <TabGroup>
        <TabList className="tabs">
          <Tab className="tab">Queue</Tab>
          <Tab className="tab">History</Tab>
          <Tab className="tab">Pilot</Tab>
        </TabList>
        <TabPanels>
          <TabPanel>
            <div className="layout">
              <section className="panel">
                <div className="panel-head">
                  <h2>Jobs</h2>
                  <button className="btn primary" type="button" onClick={() => setDialog(true)}>
                    New job
                  </button>
                </div>
                <div className="panel-body">
                  {jobs.isError && <p className="error">The API is not reachable. Start it on port 8765.</p>}
                  {actionError && <p className="error">{actionError}</p>}
                  <p className="note">Queued jobs start on their own, one at a time. Pause and resume keep the checkpoint. A failed job can be retried.</p>
                  <QueueBoard
                    jobs={list}
                    selectedId={selected?.id ?? null}
                    pending={pending}
                    onSelect={setSelectedId}
                    onAction={onAction}
                  />
                </div>
              </section>
              <section className="panel">
                <div className="panel-head">
                  <h2>{selected ? selected.name : "Run"}</h2>
                  {selected && (
                    <span className={`chip ${selected.simulated ? "sim" : selected.synthetic ? "syn" : ""}`}>
                      {selected.record.toUpperCase()}
                    </span>
                  )}
                </div>
                <div className="panel-body">
                  {selected && (
                    <div className="btn-row spaced">
                      {selected.status === "running" && (
                        <button
                          className="btn"
                          type="button"
                          disabled={pausing || cancelling}
                          onClick={() => onAction(selected.id, "pause")}
                        >
                          {pauseLabel(selected, pausePending)}
                        </button>
                      )}
                      {selected.status === "paused" && (
                        <button className="btn primary" type="button" onClick={() => onAction(selected.id, "resume")}>Resume</button>
                      )}
                      {selected.status === "failed" && (
                        <button
                          className="btn primary"
                          type="button"
                          disabled={retryPending}
                          onClick={() => onAction(selected.id, "retry")}
                        >
                          {retryPending ? "Retrying…" : "Retry"}
                        </button>
                      )}
                      {selected.status !== "completed" && selected.status !== "cancelled" && selected.status !== "failed" && (
                        <button
                          className="btn quiet"
                          type="button"
                          disabled={cancelling}
                          onClick={() => onAction(selected.id, "cancel")}
                        >
                          {cancelLabel(selected, cancelPending)}
                        </button>
                      )}
                    </div>
                  )}
                  {pausing && selected?.model === "seg" && !selected.simulated && (
                    <p className="note">YOLO pauses at the end of the current epoch. The button stays disabled until that checkpoint is written.</p>
                  )}
                  {pausing && selected && (selected.model !== "seg" || selected.simulated) && (
                    <p className="note">Pause is requested. The worker stops after the current optimizer step and keeps the checkpoint.</p>
                  )}
                  {cancelling && (
                    <p className="note">Cancel is requested. The worker stops after the current step and this run will not stay resumable.</p>
                  )}
                  <RunView job={selected} />
                </div>
              </section>
            </div>
          </TabPanel>
          <TabPanel>
            <HistoryView jobs={list} onSelect={setSelectedId} />
          </TabPanel>
          <TabPanel>
            <PilotView />
          </TabPanel>
        </TabPanels>
      </TabGroup>

      <NewJobDialog open={dialog} onClose={() => setDialog(false)} onCreate={onCreate} />
    </div>
  );
}
