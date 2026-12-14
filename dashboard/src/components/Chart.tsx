export interface Series {
  name: string;
  color: string;
  unit: string;
  points: { x: number; y: number }[];
}

function extent(values: number[]): [number, number] {
  if (values.length === 0) return [0, 1];
  const min = Math.min(...values);
  const max = Math.max(...values);
  let lo = min;
  let hi = max;
  if (lo === hi) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  if (min >= 0) lo = Math.max(0, lo);
  return [lo, hi];
}

export function Chart({ series, xLabel }: { series: Series[]; xLabel: string }) {
  const width = 640;
  const height = 220;
  const pad = { l: 48, r: 12, t: 12, b: 32 };
  const usable = series.filter((item) => item.points.length > 0);
  const xs = usable.flatMap((item) => item.points.map((point) => point.x));
  const ys = usable.flatMap((item) => item.points.map((point) => point.y));
  const [x0, x1] = extent(xs);
  const [y0, y1] = extent(ys);
  const sx = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const sy = (y: number) => pad.t + (1 - (y - y0) / (y1 - y0)) * (height - pad.t - pad.b);

  if (usable.length === 0) {
    return <p className="empty">No points yet. They appear after the first optimizer step.</p>;
  }

  const yTicks = [y0, (y0 + y1) / 2, y1];
  return (
    <div>
      <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={xLabel}>
        {yTicks.map((tick) => (
          <g key={tick}>
            <line x1={pad.l} x2={width - pad.r} y1={sy(tick)} y2={sy(tick)} stroke="var(--line)" />
            <text x={pad.l - 8} y={sy(tick) + 4} textAnchor="end">
              {tick.toFixed(1)}
            </text>
          </g>
        ))}
        <text x={width / 2} y={height - 6} textAnchor="middle">
          {xLabel}
        </text>
        {usable.map((item) => {
          const d = item.points
            .map((point, index) => `${index === 0 ? "M" : "L"} ${sx(point.x).toFixed(1)} ${sy(point.y).toFixed(1)}`)
            .join(" ");
          return <path key={item.name} d={d} fill="none" stroke={item.color} strokeWidth="2" />;
        })}
      </svg>
      <div className="legend">
        {usable.map((item) => (
          <span key={item.name}>
            <i className="swatch" style={{ background: item.color }} />
            {item.name}
            {item.unit ? ` (${item.unit})` : ""}
          </span>
        ))}
      </div>
    </div>
  );
}
