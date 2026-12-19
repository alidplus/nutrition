import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { useMemo } from "react";
import { cancelLabel, pauseLabel, type JobAction } from "../api";
import type { Job } from "../types";

function RecordChip({ job }: { job: Job }) {
  if (job.simulated) return <span className="chip sim">SIMULATED</span>;
  if (job.synthetic) return <span className="chip syn">SYNTHETIC</span>;
  return <span className="chip">MEASURED</span>;
}

function statusLabel(job: Job): string {
  if (job.status === "running" && job.pause_requested) return "pausing";
  if (job.status === "running" && job.cancel_requested) return "cancelling";
  return job.status;
}

function StatusChip({ job }: { job: Job }) {
  const running = job.status === "running";
  const failed = job.status === "failed";
  return (
    <span className={`chip ${running ? "run" : ""} ${failed ? "fail" : ""}`}>
      {running && <i className="dot" />}
      {statusLabel(job)}
    </span>
  );
}

export function QueueBoard({
  jobs,
  selectedId,
  pending,
  onSelect,
  onAction,
}: {
  jobs: Job[];
  selectedId: string | null;
  pending: { id: string; action: JobAction } | null;
  onSelect: (id: string) => void;
  onAction: (id: string, action: JobAction, body?: object) => void;
}) {
  const columns = useMemo(() => {
    const helper = createColumnHelper<Job>();
    return [
      helper.accessor("name", {
        header: "Job",
        cell: (info) => {
          const job = info.row.original;
          return (
            <div>
              <button className="link" type="button" onClick={() => onSelect(job.id)}>
                {info.getValue()}
              </button>
              {job.status === "failed" && job.error && (
                <p className="job-error" title={job.error}>{job.error}</p>
              )}
            </div>
          );
        },
      }),
      helper.display({
        id: "record",
        header: "Record",
        cell: (info) => <RecordChip job={info.row.original} />,
      }),
      helper.accessor("status", {
        header: "Status",
        cell: (info) => <StatusChip job={info.row.original} />,
      }),
      helper.accessor("pct_complete", {
        header: "Steps",
        cell: (info) => `${Math.round(info.getValue() * 100)}%`,
      }),
      helper.accessor("priority", { header: "Pri" }),
      helper.display({
        id: "actions",
        header: "",
        cell: (info) => {
          const job = info.row.original;
          const pausePending = pending?.id === job.id && pending.action === "pause";
          const cancelPending = pending?.id === job.id && pending.action === "cancel";
          const retryPending = pending?.id === job.id && pending.action === "retry";
          const pausing = job.status === "running" && (job.pause_requested || pausePending);
          const cancelling = job.status === "running" && (job.cancel_requested || cancelPending);
          return (
            <Menu>
              <MenuButton className="btn quiet">Actions</MenuButton>
              <MenuItems anchor="bottom end" className="menu-items">
                {job.status === "running" && (
                  <MenuItem disabled={pausing || cancelling}>
                    <button type="button" disabled={pausing || cancelling} onClick={() => onAction(job.id, "pause")}>
                      {pauseLabel(job, pausePending)}
                    </button>
                  </MenuItem>
                )}
                {job.status === "paused" && (
                  <MenuItem>
                    <button type="button" onClick={() => onAction(job.id, "resume")}>Resume</button>
                  </MenuItem>
                )}
                {job.status === "failed" && (
                  <MenuItem disabled={retryPending}>
                    <button type="button" disabled={retryPending} onClick={() => onAction(job.id, "retry")}>
                      {retryPending ? "Retrying…" : "Retry"}
                    </button>
                  </MenuItem>
                )}
                {job.status !== "completed" && job.status !== "cancelled" && job.status !== "failed" && (
                  <MenuItem disabled={cancelling}>
                    <button type="button" disabled={cancelling} onClick={() => onAction(job.id, "cancel")}>
                      {cancelLabel(job, cancelPending)}
                    </button>
                  </MenuItem>
                )}
                {(job.status === "queued" || job.status === "paused") && (
                  <>
                    <MenuItem>
                      <button type="button" onClick={() => onAction(job.id, "move", { direction: "up" })}>Move up</button>
                    </MenuItem>
                    <MenuItem>
                      <button type="button" onClick={() => onAction(job.id, "move", { direction: "down" })}>Move down</button>
                    </MenuItem>
                  </>
                )}
                {job.status !== "completed" && job.status !== "cancelled" && job.status !== "failed" && (
                  <MenuItem>
                    <button type="button" onClick={() => onAction(job.id, "priority", { priority: job.priority + 1 })}>
                      Raise priority
                    </button>
                  </MenuItem>
                )}
              </MenuItems>
            </Menu>
          );
        },
      }),
    ];
  }, [onAction, onSelect, pending]);

  const table = useReactTable({ data: jobs, columns, getCoreRowModel: getCoreRowModel() });

  if (jobs.length === 0) {
    return <p className="empty">The queue is empty. Add a simulated run to walk the screen without training.</p>;
  }

  return (
    <div className="scroll">
      <table className="data">
        <thead>
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id}>
              {group.headers.map((header) => (
                <th key={header.id}>{flexRender(header.column.columnDef.header, header.getContext())}</th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => (
            <tr key={row.id} className={row.original.id === selectedId ? "picked" : ""}>
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
