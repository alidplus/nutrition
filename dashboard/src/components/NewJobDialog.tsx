import { Dialog, DialogBackdrop, DialogPanel, DialogTitle, Listbox, ListboxButton, ListboxOption, ListboxOptions } from "@headlessui/react";
import { useState, type FormEvent } from "react";
import type { JobDraft } from "../types";

const KINDS = [
  { id: "simulated", label: "Simulated demo" },
  { id: "synthetic", label: "Synthetic CPU loop" },
  { id: "finetune", label: "Fine-tune from a checkpoint" },
  { id: "manifest", label: "Real manifest" },
] as const;

type Kind = (typeof KINDS)[number]["id"];

export function NewJobDialog({
  open,
  onClose,
  onCreate,
}: {
  open: boolean;
  onClose: () => void;
  onCreate: (draft: JobDraft) => Promise<void>;
}) {
  const [kind, setKind] = useState<Kind>("simulated");
  const [name, setName] = useState("Demo volume");
  const [model, setModel] = useState<"volume" | "seg">("volume");
  const [epochs, setEpochs] = useState(4);
  const [seed, setSeed] = useState(7);
  const [priority, setPriority] = useState(0);
  const [checkpoint, setCheckpoint] = useState("");
  const [manifest, setManifest] = useState("");
  const [yolo, setYolo] = useState("");
  const [confirmReal, setConfirmReal] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    const stepsPerEpoch = 12;
    const draft: JobDraft = {
      name: name.trim() || "Untitled",
      model,
      job_type: kind === "finetune" ? "finetune" : kind === "simulated" ? "simulated" : "from_scratch",
      dataset_label: kind === "manifest" ? "manifest" : kind === "simulated" ? "simulated" : "synthetic",
      priority,
      seed,
      epochs,
      batch_size: 4,
      lr: 1e-4,
      confirm_real: kind === "manifest" && confirmReal,
      manifest: kind === "manifest" && model === "volume" ? manifest : null,
      yolo_data: kind === "manifest" && model === "seg" ? yolo : null,
      init_checkpoint: kind === "finetune" ? checkpoint : null,
      sim:
        kind === "simulated"
          ? { steps: epochs * stepsPerEpoch, step_ms: 250, n_dishes: 12, steps_per_epoch: stepsPerEpoch }
          : {},
      synthetic: kind === "synthetic" || kind === "finetune" ? { n_dishes: 8, img_size: 16 } : {},
      overrides: kind === "synthetic" || kind === "finetune" ? { "train.device": "cpu", "train.num_workers": "0" } : {},
    };
    if (kind === "finetune" && !checkpoint.trim()) {
      setError("Fine-tune needs a checkpoint path.");
      return;
    }
    if (kind === "manifest" && !confirmReal) {
      setError("Real data needs the confirmation box. This screen is for a rehearsal unless you mean to train.");
      return;
    }
    setBusy(true);
    try {
      await onCreate(draft);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not queue the job.");
    } finally {
      setBusy(false);
    }
  }

  const current = KINDS.find((item) => item.id === kind) ?? KINDS[0];

  return (
    <Dialog open={open} onClose={onClose} className="dialog-root">
      <DialogBackdrop className="backdrop" />
      <div className="dialog">
        <DialogPanel className="dialog-panel">
          <DialogTitle>New job</DialogTitle>
          <p className="note">Simulated jobs draw labeled curves. They do not train a model.</p>
          <form className="form" onSubmit={submit}>
            <label>
              Name
              <input value={name} onChange={(event) => setName(event.target.value)} />
            </label>
            <label>
              Kind
              <Listbox value={kind} onChange={setKind}>
                <ListboxButton className="listbox-btn">{current.label}</ListboxButton>
                <ListboxOptions anchor="bottom start" className="listbox-options">
                  {KINDS.map((item) => (
                    <ListboxOption key={item.id} value={item.id}>
                      {item.label}
                    </ListboxOption>
                  ))}
                </ListboxOptions>
              </Listbox>
            </label>
            <label>
              Model
              <Listbox value={model} onChange={setModel}>
                <ListboxButton className="listbox-btn">{model === "volume" ? "Volume" : "Segmentation"}</ListboxButton>
                <ListboxOptions anchor="bottom start" className="listbox-options">
                  <ListboxOption value="volume">Volume</ListboxOption>
                  <ListboxOption value="seg">Segmentation</ListboxOption>
                </ListboxOptions>
              </Listbox>
            </label>
            <div className="pair">
              <label>
                Epochs
                <input type="number" min={1} value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} />
              </label>
              <label>
                Seed
                <input type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
              </label>
            </div>
            <label>
              Priority
              <input type="number" value={priority} onChange={(event) => setPriority(Number(event.target.value))} />
            </label>
            {kind === "finetune" && (
              <label>
                Checkpoint path
                <input value={checkpoint} onChange={(event) => setCheckpoint(event.target.value)} placeholder="runs/…/best.pt" />
              </label>
            )}
            {kind === "manifest" && model === "volume" && (
              <label>
                Manifest
                <input value={manifest} onChange={(event) => setManifest(event.target.value)} />
              </label>
            )}
            {kind === "manifest" && model === "seg" && (
              <label>
                YOLO data yaml
                <input value={yolo} onChange={(event) => setYolo(event.target.value)} />
              </label>
            )}
            {kind === "manifest" && (
              <label className="check">
                <input type="checkbox" checked={confirmReal} onChange={(event) => setConfirmReal(event.target.checked)} />
                This job reads the real dataset
              </label>
            )}
            {error && <p className="error">{error}</p>}
            <div className="btn-row">
              <button className="btn primary" type="submit" disabled={busy}>
                {busy ? "Queuing…" : "Queue job"}
              </button>
              <button className="btn quiet" type="button" onClick={onClose}>
                Close
              </button>
            </div>
          </form>
        </DialogPanel>
      </div>
    </Dialog>
  );
}
