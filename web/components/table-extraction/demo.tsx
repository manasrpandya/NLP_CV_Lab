"use client";

import { useEffect, useRef, useState } from "react";
import { Tip } from "@/components/ui/tip";
import { type Box, type Mode, type Table, csv, pageBox, rowCount, uprightCrop } from "@/lib/table-extraction/geometry";
import type { Reply, Request } from "@/lib/table-extraction/protocol";
import type { Worker as OcrWorker } from "tesseract.js";

const samples = [
  { name: "field survey", asset: "survey.png" },
  { name: "stock sheet", asset: "stock.png" },
  { name: "budget summary", asset: "budget.png" },
].map(sample => ({ ...sample, url: `/table-extraction/${sample.asset}` }));

const modes = [
  { value: "transformer", title: "table transformer", hint: "finds tables without borders",
    detail: "the model looks for table layouts, then reads the grid and the text." },
  { value: "lines", title: "ruled lines", hint: "looks for intersecting lines",
    detail: "straight lines mark the table boundary. the same grid and text readers work inside it." },
] as const;
type Source = { name: string; url: string; file?: File };
type Result = Extract<Reply, { type: "result" }>;

function download(text: string, mime: string, name: string) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function clearRules(image: ImageData) {
  const { width: w, height: h, data } = image;
  const rows = new Uint32Array(h);
  const cols = new Uint32Array(w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = 4 * (y * w + x);
      if (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2] <= 185) {
        rows[y]++;
        cols[x]++;
      }
    }
  }
  const rowRule = rows.map((n, y) => Number(n >= 0.8 * w && Math.min(y, h - y - 1) < 0.12 * h));
  const colRule = cols.map((n, x) => Number(n >= 0.8 * h && Math.min(x, w - x - 1) < 0.12 * w));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (rowRule[y] || colRule[x]) data.fill(255, 4 * (y * w + x), 4 * (y * w + x) + 3);
    }
  }
}

async function ocrCell(crop: OffscreenCanvas, [x1, y1, x2, y2]: Box, reader: OcrWorker) {
  const x = Math.round(x1), y = Math.round(y1);
  const w = Math.round(x2) - x, h = Math.round(y2) - y;
  if (Math.min(w, h) < 2) return "";
  const scale = Math.min(2, 1600 / Math.max(w, h));
  const canvas = new OffscreenCanvas(Math.ceil(w * scale) + 16, Math.ceil(h * scale) + 16);
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  const cell = new OffscreenCanvas(w, h);
  const cellCtx = cell.getContext("2d", { willReadFrequently: true })!;
  cellCtx.drawImage(crop, x, y, w, h, 0, 0, w, h);
  const image = cellCtx.getImageData(0, 0, w, h);
  clearRules(image);
  cellCtx.putImageData(image, 0, 0);
  ctx.drawImage(cell, 8, 8, w * scale, h * scale);
  const { data } = await reader.recognize(await canvas.convertToBlob());
  return data.text.normalize("NFKC").trim().replace(/\s+/g, " ");
}

function PagePreview({ source, output, selected, status, onSelect }: {
  source: Source; output?: Result | null; selected?: number; status?: string; onSelect?: (i: number) => void;
}) {
  const place = ([x1, y1, x2, y2]: Box) => ({
    left: `${100 * x1 / output!.width}%`, top: `${100 * y1 / output!.height}%`,
    width: `${100 * (x2 - x1) / output!.width}%`, height: `${100 * (y2 - y1) / output!.height}%`,
  });
  return (
    <div className="relative grid min-h-40 place-items-center overflow-hidden rounded-md border border-line bg-card p-2 sm:p-3">
      <div className="relative w-fit max-w-full">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={source.url} alt={`${source.name} document`} className="block max-h-[42rem] max-w-full object-contain" />
        {output?.tables.map((table, i) => (
          <button key={i} type="button" aria-label={`select table ${i + 1}`} aria-pressed={selected === i}
            onClick={() => onSelect?.(i)} style={place(table.region.box)}
            className={`absolute border-2 text-left ${selected === i ? "border-blue-700" : "border-blue-600/70"}`}>
            <span className="absolute -top-5 left-0 rounded-t-sm bg-blue-700 px-1.5 text-xs text-white">{i + 1}</span>
          </button>
        ))}
        {output?.tables[selected ?? 0]?.cells.map(cell => (
          <span key={`${cell.row}/${cell.col}`} style={place(pageBox(output.tables[selected ?? 0], cell.box))}
            className={`pointer-events-none absolute ${cell.rows > 1 || cell.cols > 1
              ? "border border-amber-600 bg-amber-400/15" : "border border-emerald-700/65"}`} />
        ))}
      </div>
      {status && <div role="status" className="absolute inset-0 grid place-items-center bg-bg/65 p-4">
        <span className="rounded-md border border-line bg-card px-4 py-2 text-center text-sm shadow-sm">{status}</span>
      </div>}
    </div>
  );
}

function EditableTable({ table, index, source, onEdit }: {
  table: Table; index: number; source: Source; onEdit: (i: number, text: string) => void;
}) {
  const rows = Array.from({ length: rowCount(table.cells) }, () => [] as number[]);
  table.cells.forEach((cell, i) => rows[cell.row].push(i));
  const filename = `${source.name.replace(/\.[^.]+$/, "").replace(/[^a-z0-9]+/gi, "-") || "document"}-table-${index + 1}`;
  const action = "rounded-md border border-line px-3 py-2 text-sm hover:border-acc hover:text-acc";
  return (
    <div className="mt-5 rounded-md border border-line bg-card">
      <div className="flex flex-wrap items-center justify-between gap-3 p-3">
        <h3 className="font-medium">extracted table <Tip>edit any cell before downloading. amber outlines mark merged cells.</Tip></h3>
        <div className="flex flex-wrap gap-2">
          <button className={action} onClick={() => download(csv(table.cells), "text/csv;charset=utf-8", filename + ".csv")}>
            download CSV
          </button>
          <button className={action} onClick={() => download(
            JSON.stringify({ table: index + 1, box: table.region.box, rotated: table.rotated,
              cells: table.cells.map(cell => ({ ...cell, box: pageBox(table, cell.box) })) }, null, 2),
            "application/json", filename + ".json",
          )}>download JSON</button>
        </div>
      </div>
      <div className="max-h-[30rem] overflow-auto border-t border-line">
        <table className="w-full border-collapse text-sm">
          <caption className="sr-only">editable table {index + 1}</caption>
          <tbody>{rows.map((indices, row) => <tr key={row}>{indices.map(i => {
            const cell = table.cells[i];
            return <td key={cell.col} rowSpan={cell.rows} colSpan={cell.cols} className="min-w-28 border border-line p-0">
              <input aria-label={`row ${row + 1}, column ${cell.col + 1}`} value={cell.text}
                onChange={event => onEdit(i, event.target.value)}
                className="w-full min-w-28 bg-transparent px-2 py-1.5 focus:outline-2 focus:-outline-offset-2 focus:outline-acc" />
            </td>;
          })}</tr>)}</tbody>
        </table>
      </div>
    </div>
  );
}

export function Demo() {
  const [job, setJob] = useState({ id: 1, source: samples[0] as Source, mode: "transformer" as Mode });
  const [result, setResult] = useState<Result | null>(null);
  const [selected, setSelected] = useState(0);
  const [status, setStatus] = useState("opening document");
  const [error, setError] = useState("");
  const [uploadError, setUploadError] = useState("");
  const worker = useRef<Worker | null>(null);
  const uploadUrl = useRef<string | null>(null);

  useEffect(() => {
    const thread = new Worker(new URL("../../lib/table-extraction/worker.ts", import.meta.url), { type: "module" });
    worker.current = thread;
    return () => {
      thread.terminate();
      worker.current = null;
      if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
    };
  }, []);

  useEffect(() => {
    let active = true;
    let reader: OcrWorker | undefined;
    const controller = new AbortController();
    const thread = worker.current!;
    let image: Blob;
    async function read(reply: Result) {
      const count = reply.tables.reduce((n, table) => n + table.cells.length, 0);
      if (!count) {
        setResult(reply);
        setStatus("");
        return;
      }
      const lib = await import("tesseract.js");
      if (!active) return;
      setStatus("starting the text reader");
      const version = "7.0.0";
      reader = await lib.createWorker("eng", lib.OEM.LSTM_ONLY, {
        workerPath: `https://cdn.jsdelivr.net/npm/tesseract.js@${version}/dist/worker.min.js`,
        corePath: `https://cdn.jsdelivr.net/npm/tesseract.js-core@${version}`,
        langPath: "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd",
        gzip: false,
        logger: message => {
          if (active && message.status === "loading language traineddata") setStatus("downloading the english text reader");
        },
      });
      try {
        if (!active) return;
        await reader.setParameters({ tessedit_pageseg_mode: lib.PSM.SINGLE_BLOCK });
        const im = await createImageBitmap(image);
        try {
          let done = 0;
          for (const table of reply.tables) {
            if (!active) return;
            const crop = uprightCrop(im, table.crop, table.rotated);
            for (const cell of table.cells) {
              if (!active) return;
              setStatus(`reading cell ${++done} of ${count}`);
              cell.text = await ocrCell(crop, cell.box, reader);
            }
          }
        } finally {
          im.close();
        }
        if (active) {
          setResult(reply);
          setStatus("");
        }
      } finally {
        if (reader) {
          void reader.terminate();
          reader = undefined;
        }
      }
    }

    const fail = (err: unknown) => {
      if (!active) return;
      setError(err instanceof Error ? err.message : String(err));
      setStatus("");
    };
    thread.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (!active || data.id !== job.id) return;
      if (data.type === "status") setStatus(data.text);
      if (data.type === "error") fail(new Error(data.text));
      if (data.type === "result") void read(data).catch(err => {
        if (!active) return;
        setResult(data);
        fail(new Error(`could not finish reading cell text: ${err instanceof Error ? err.message : String(err)}`));
      });
    };
    thread.onerror = event => fail(new Error(event.message || "could not start the table reader"));
    const get = job.source.file ? Promise.resolve(job.source.file) : fetch(job.source.url, { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error("could not open the sample");
        return response.blob();
      });
    void get.then(blob => {
      if (!active) return;
      image = blob;
      const request: Request = { id: job.id, image, mode: job.mode,
        wasm: new URLSearchParams(window.location.search).get("ep") === "wasm" };
      thread.postMessage(request);
    }).catch(fail);
    return () => {
      active = false;
      controller.abort();
      if (reader) void reader.terminate();
    };
  }, [job]);

  function run(source: Source, mode: Mode) {
    setError("");
    setSelected(0);
    setResult(null);
    setStatus("opening document");
    setJob(old => ({ id: old.id + 1, source, mode }));
  }

  function selectSource(source: Source) {
    if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
    uploadUrl.current = source.file ? source.url : null;
    setUploadError("");
    run(source, job.mode);
  }

  const table = result?.tables[selected];
  const choice = "rounded-md border px-3 py-2 text-left text-sm transition-colors hover:border-acc";
  return (
    <section aria-label="table extraction demo">
      <h2 className="mb-3 font-serif text-xl">1. pick a document</h2>
      <div className="mb-7 flex flex-wrap gap-2">
        {samples.map(sample => <button key={sample.url} type="button" aria-pressed={job.source.url === sample.url}
          onClick={() => selectSource(sample)} className={`${choice} ${job.source.url === sample.url ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
          {sample.name}
        </button>)}
        <label className={`${choice} cursor-pointer border-line bg-card focus-within:outline-2 focus-within:outline-acc`}>
          upload image
          <input type="file" accept="image/*" className="sr-only"
            aria-label="upload document image" onChange={event => {
              const file = event.target.files?.[0];
              event.target.value = "";
              if (!file) return;
              if (file.type && !file.type.startsWith("image/")) {
                setUploadError("pick a document image.");
                return;
              }
              selectSource({ file, name: file.name, url: URL.createObjectURL(file) });
            }} />
        </label>
      </div>
      {uploadError && <p role="alert" className="mb-4 text-sm text-acc">{uploadError}</p>}
      <h2 className="mb-3 font-serif text-xl">2. pick a method</h2>
      <div className="grid grid-cols-2 gap-2">
        {modes.map(mode => <button key={mode.value} type="button" aria-pressed={job.mode === mode.value}
          onClick={() => { if (job.mode !== mode.value) run(job.source, mode.value); }}
          className={`${choice} min-h-20 ${job.mode === mode.value ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
          <span className="flex flex-wrap items-center gap-2 font-medium">{mode.title}
            {mode.value === "transformer" && <span className="rounded-sm bg-acc px-1.5 text-xs text-bg">best</span>}
          </span>
          <span className="mt-1 block text-xs text-mute">{mode.hint}</span>
        </button>)}
      </div>
      <p className="my-3 text-sm text-mute">{modes.find(mode => mode.value === job.mode)?.detail}</p>
      <div className="grid items-start gap-3 sm:grid-cols-2">
        <div><h3 className="mb-1.5 text-sm text-mute">document</h3><PagePreview source={job.source} /></div>
        <div><h3 className="mb-1.5 text-sm text-mute">tables and cells <Tip>blue marks the table. green marks the cells. amber marks cells that span several rows or columns.</Tip></h3>
          <PagePreview source={job.source} output={result} selected={selected} status={status} onSelect={setSelected} />
        </div>
      </div>
      {error && <div role="alert" className="mt-3 flex flex-wrap items-center gap-3 text-sm">
        <span>{error}</span><button className={`${choice} border-line`} onClick={() => run(job.source, job.mode)}>try again</button>
      </div>}
      {result && !result.tables.length && <p className="mt-4 text-sm">no tables found with this method.</p>}
      {result && result.tables.length > 1 && <div className="mt-4 flex flex-wrap gap-2">
        {result.tables.map((_, i) => <button key={i} type="button" aria-pressed={i === selected} onClick={() => setSelected(i)}
          className={`${choice} ${i === selected ? "border-acc bg-acc/10" : "border-line"}`}>table {i + 1}</button>)}
      </div>}
      {table && (table.cells.length
        ? <EditableTable table={table} index={selected} source={job.source} onEdit={(i, text) => {
          setResult(prior => prior && { ...prior, tables: prior.tables.map((t, j) =>
            j !== selected ? t : { ...t, cells: t.cells.map((c, k) => k === i ? { ...c, text } : c) }) });
        }} />
        : <p className="mt-4 text-sm">a table was found, but the grid reader could not find both rows and columns.</p>)}
    </section>
  );
}
