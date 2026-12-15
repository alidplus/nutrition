import { Switch } from "@headlessui/react";
import { Tab, TabGroup, TabList, TabPanel, TabPanels } from "@headlessui/react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { createJob, fetchGpu, fetchJobs, postAction } from "./api";
import { HistoryView } from "./components/HistoryView";
import { NewJobDialog } from "./components/NewJobDialog";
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

  async function onCreate(draft: JobDraft) {
    const job = await createJob(draft);
    await client.invalidateQueries({ queryKey: ["jobs"] });
    setSelectedId(job.id);
  }

  async function onAction(id: string, action: "pause" | "resume" | "cancel" | "priority" | "move", body?: object) {
    setActionError(null);
    try {
      await postAction(id, action, body);
      await client.invalidateQueries({ queryKey: ["jobs"] });
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "The queue refused that action.");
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
                  <p className="note">Queued jobs start on their own, one at a time. Pause and resume keep the checkpoint.</p>
                  <QueueBoard jobs={list} selectedId={selected?.id ?? null} onSelect={setSelectedId} onAction={onAction} />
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
                        <button className="btn" type="button" onClick={() => onAction(selected.id, "pause")}>Pause</button>
                      )}
                      {selected.status === "paused" && (
                        <button className="btn primary" type="button" onClick={() => onAction(selected.id, "resume")}>Resume</button>
                      )}
                      {selected.status !== "completed" && selected.status !== "cancelled" && selected.status !== "failed" && (
                        <button className="btn quiet" type="button" onClick={() => onAction(selected.id, "cancel")}>Cancel</button>
                      )}
                    </div>
                  )}
                  <RunView job={selected} />
                </div>
              </section>
            </div>
          </TabPanel>
          <TabPanel>
            <HistoryView jobs={list} />
          </TabPanel>
        </TabPanels>
      </TabGroup>

      <NewJobDialog open={dialog} onClose={() => setDialog(false)} onCreate={onCreate} />
    </div>
  );
}
