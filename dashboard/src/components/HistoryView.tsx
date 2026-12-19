import { useQueries } from "@tanstack/react-query";
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { useMemo, useState } from "react";
import { fetchMetrics, formatWhen } from "../api";
import type { Job } from "../types";
import { Chart, type Series } from "./Chart";

const COLORS = ["var(--chart-loss)", "var(--chart-mae)", "var(--syn)", "var(--bad)"];

export function HistoryView({ jobs, onSelect }: { jobs: Job[]; onSelect?: (id: string) => void }) {
  const done = jobs.filter((job) => job.status === "completed" || job.status === "failed" || job.status === "cancelled");
  const [picked, setPicked] = useState<string[]>([]);
  const queries = useQueries({
    queries: picked.map((id) => ({
      queryKey: ["metrics", id],
      queryFn: () => fetchMetrics(id),
    })),
  });

  const columns = useMemo(() => {
    const helper = createColumnHelper<Job>();
    return [
      helper.display({
        id: "pick",
        header: "Compare",
        cell: (info) => {
          const id = info.row.original.id;
          return (
            <input
              type="checkbox"
              checked={picked.includes(id)}
              aria-label={`Compare ${info.row.original.name}`}
              onChange={() =>
                setPicked((current) =>
                  current.includes(id) ? current.filter((item) => item !== id) : [...current, id].slice(-4),
                )
              }
            />
          );
        },
      }),
      helper.accessor("name", {
        header: "Run",
        cell: (info) => {
          const job = info.row.original;
          return (
            <div>
              {onSelect ? (
                <button className="link" type="button" onClick={() => onSelect(job.id)}>
                  {info.getValue()}
                </button>
              ) : (
                info.getValue()
              )}
              {job.status === "failed" && job.error && (
                <p className="job-error" title={job.error}>{job.error}</p>
              )}
            </div>
          );
        },
      }),
      helper.accessor("status", {
        header: "Status",
        cell: (info) => (
          <span className={`chip ${info.getValue() === "failed" ? "fail" : ""}`}>{info.getValue()}</span>
        ),
      }),
      helper.accessor("record", {
        header: "Record",
        cell: (info) => <span className={`chip ${info.getValue() === "simulated" ? "sim" : info.getValue() === "synthetic" ? "syn" : ""}`}>{info.getValue().toUpperCase()}</span>,
      }),
      helper.accessor("model", { header: "Model" }),
      helper.accessor("final_loss", {
        header: "Loss",
        cell: (info) => (info.getValue() == null ? "—" : info.getValue()!.toFixed(3)),
      }),
      helper.accessor("final_mae_ml", {
        header: "MAE mL",
        cell: (info) => (info.getValue() == null ? "—" : info.getValue()!.toFixed(1)),
      }),
      helper.accessor("seed", { header: "Seed" }),
      helper.accessor("created_at", { header: "Queued", cell: (info) => formatWhen(info.getValue()) }),
    ];
  }, [onSelect, picked]);

  const table = useReactTable({ data: done, columns, getCoreRowModel: getCoreRowModel() });
  const series: Series[] = picked.map((id, index) => {
    const job = jobs.find((item) => item.id === id);
    const points = (queries[index]?.data ?? [])
      .filter((point) => point.name === "loss" && point.split === "train")
      .map((point) => ({ x: point.step, y: point.value }));
    return {
      name: job?.name ?? id,
      color: COLORS[index % COLORS.length],
      unit: "",
      points,
    };
  });

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Run history</h2>
      </div>
      <div className="panel-body">
        <p className="note">Check up to four finished runs. The chart overlays their training loss. Simulated rows stay marked.</p>
        {done.length === 0 ? (
          <p className="empty">No finished runs in this queue yet.</p>
        ) : (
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
                  <tr key={row.id}>
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {picked.length > 0 && <Chart series={series} xLabel="optimizer step" />}
      </div>
    </section>
  );
}
