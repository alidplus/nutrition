import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { useMemo } from "react";
import type { Job } from "../types";

function RecordChip({ job }: { job: Job }) {
  if (job.simulated) return <span className="chip sim">SIMULATED</span>;
  if (job.synthetic) return <span className="chip syn">SYNTHETIC</span>;
  return <span className="chip">MEASURED</span>;
}

function StatusChip({ job }: { job: Job }) {
  const running = job.status === "running";
  const failed = job.status === "failed";
  return (
    <span className={`chip ${running ? "run" : ""} ${failed ? "fail" : ""}`}>
      {running && <i className="dot" />}
      {job.status}
    </span>
  );
}

export function QueueBoard({
  jobs,
  selectedId,
  onSelect,
  onAction,
}: {
  jobs: Job[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onAction: (id: string, action: "pause" | "resume" | "cancel" | "priority" | "move", body?: object) => void;
}) {
  const columns = useMemo(() => {
    const helper = createColumnHelper<Job>();
    return [
      helper.accessor("name", {
        header: "Job",
        cell: (info) => (
          <button className="link" type="button" onClick={() => onSelect(info.row.original.id)}>
            {info.getValue()}
          </button>
        ),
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
          return (
            <Menu>
              <MenuButton className="btn quiet">Actions</MenuButton>
              <MenuItems anchor="bottom end" className="menu-items">
                {job.status === "running" && (
                  <MenuItem>
                    <button type="button" onClick={() => onAction(job.id, "pause")}>Pause</button>
                  </MenuItem>
                )}
                {job.status === "paused" && (
                  <MenuItem>
                    <button type="button" onClick={() => onAction(job.id, "resume")}>Resume</button>
                  </MenuItem>
                )}
                {job.status !== "completed" && job.status !== "cancelled" && (
                  <MenuItem>
                    <button type="button" onClick={() => onAction(job.id, "cancel")}>Cancel</button>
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
  }, [onAction, onSelect]);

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
