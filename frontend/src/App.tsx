import { useEffect, useRef, useState } from 'react'
type Scan = { id: number; file: File; url: string; status: 'queued' | 'running' | 'done' | 'error'; error?: string
  normal?: number; pneumonia?: number; cams?: Record<string, string>; tta?: boolean; ms?: number; note: string }
const pc = (v: number) => `${(v * 100).toFixed(1)}%`

export default function App() {
  const [scans, setScans] = useState<Scan[]>([])
  const [sel, setSel] = useState(0)
  const [model, setModel] = useState('Loading model…')
  const [th, setTh] = useState(0.5)
  const [tta, setTta] = useState(false)
  const [cam, setCam] = useState(true)
  const [layer, setLayer] = useState('pneumonia')
  const [view, setView] = useState({ opacity: 45, zoom: 100, bright: 100, contrast: 100, invert: false, split: false })
  const [filter, setFilter] = useState('ALL')
  const [busy, setBusy] = useState(false)
  const next = useRef(1)

  useEffect(() => {
    fetch('/api/health').then(async r => { const d = await r.json(); if (!r.ok) throw new Error(d.detail); setModel(`Model ready (${d.device})`) })
      .catch(e => setModel(`Model unavailable: ${e.message}`))
  }, [])

  const patch = (id: number, p: Partial<Scan>) => setScans(all => all.map(s => s.id === id ? { ...s, ...p } : s))
  const add = (list: FileList | null) => {
    const fresh = Array.from(list ?? []).filter(f => f.type.startsWith('image/')).map(file => ({ id: next.current++, file, url: URL.createObjectURL(file), status: 'queued' as const, note: '' }))
    if (fresh.length) { setScans(a => [...a, ...fresh]); setSel(fresh[0].id) }
  }
  async function run(targets: Scan[]) {
    setBusy(true)
    for (const s of targets) {
      patch(s.id, { status: 'running', error: undefined })
      const body = new FormData(); body.append('file', s.file); body.append('tta', String(tta)); body.append('cam', String(cam))
      const start = performance.now()
      try {
        const r = await fetch('/api/predict', { method: 'POST', body }); const d = await r.json()
        if (!r.ok) throw new Error(d.detail)
        patch(s.id, { ...d, tta, status: 'done', ms: performance.now() - start })
      } catch (e) { patch(s.id, { status: 'error', error: (e as Error).message }) }
    }
    setBusy(false)
  }
  const verdict = (s: Scan) => s.status !== 'done' ? s.status : s.pneumonia! >= th ? 'PNEUMONIA' : 'NORMAL'
  const done = scans.filter(s => s.status === 'done')
  const s = scans.find(x => x.id === sel)
  const pending = scans.filter(x => x.status === 'queued' || x.status === 'error')
  const rows = scans.filter(x => filter === 'ALL' || verdict(x) === filter)

  function exportCsv() {
    const q = (v: unknown) => { const t = String(v ?? ''); return `"${(/^[=+\-@\t\r]/.test(t) ? "'" + t : t).replace(/"/g, '""')}"` }
    const csv = [['file', 'result', 'p_pneumonia', 'p_normal', 'threshold', 'tta', 'note'], ...done.map(x => [x.file.name, verdict(x), x.pneumonia, x.normal, th, x.tta, x.note])].map(r => r.map(q).join(',')).join('\n')
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = 'cxr-results.csv'; a.click()
  }
  const picture = (overlay: boolean) => <div className="frame"><div style={{ width: `${view.zoom}%` }}>
    <img src={s!.url} alt="Chest X-ray" style={{ filter: `brightness(${view.bright}%) contrast(${view.contrast}%) invert(${view.invert ? 1 : 0})` }} />
    {overlay && s!.cams?.[layer] && <img className="over" src={s!.cams[layer]} alt="Grad-CAM heatmap" style={{ opacity: view.opacity / 100 }} />}</div></div>

  return <>
    <header><h1>SimCLR Chest X-ray Workstation</h1><span>{model}</span></header>
    <p className="warn">Research demonstration only. Not validated for diagnosis or medical decisions.</p>
    <main>
      <aside>
        <label className="drop" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); add(e.dataTransfer.files) }}>Drop X-rays or click to browse
          <input type="file" accept="image/*" multiple onChange={e => { add(e.target.files); e.target.value = '' }} /></label>
        <label><input type="checkbox" checked={tta} onChange={e => setTta(e.target.checked)} /> Mirrored test-time augmentation</label>
        <label><input type="checkbox" checked={cam} onChange={e => setCam(e.target.checked)} /> Grad-CAM explanation</label>
        <label>Pneumonia threshold: {th.toFixed(2)}<input type="range" min=".05" max=".95" step=".05" value={th} onChange={e => setTh(+e.target.value)} /></label>
        <button className="primary" disabled={busy || !pending.length} onClick={() => run(pending)}>{busy ? 'Analyzing…' : `Analyze ${pending.length} queued`}</button>
        <button disabled={busy || !s} onClick={() => run([s!])}>Re-run selected</button>
        <button disabled={busy || !scans.length} onClick={() => { scans.forEach(x => URL.revokeObjectURL(x.url)); setScans([]) }}>Clear session</button>
      </aside>

      <section className="card">
        {!s ? <p>Add one or more chest X-rays to begin.</p> : <>
          <h2>{s.file.name}</h2>
          <div className={view.split ? 'pair' : ''}>{view.split && picture(false)}{picture(true)}</div>
          <div className="controls">
            {(['opacity', 'zoom', 'bright', 'contrast'] as const).map(k => <label key={k}>{k} {view[k]}%<input type="range" min={k === 'opacity' ? 0 : 50} max={k === 'opacity' ? 100 : 250} value={view[k]} onChange={e => setView({ ...view, [k]: +e.target.value })} /></label>)}
            <label><input type="checkbox" checked={view.invert} onChange={e => setView({ ...view, invert: e.target.checked })} /> Invert</label>
            <label><input type="checkbox" checked={view.split} onChange={e => setView({ ...view, split: e.target.checked })} /> Side by side</label>
            <label>Heatmap for <select value={layer} onChange={e => setLayer(e.target.value)}><option>pneumonia</option><option>normal</option></select></label>
          </div></>}
      </section>

      <section className="card">
        <h2>Result</h2>
        {s?.status === 'done' ? <>
          <div className={`verdict ${verdict(s)}`}>{verdict(s)}</div>
          {(['normal', 'pneumonia'] as const).map(k => <label key={k}>{k}: {pc(s[k]!)}<meter min="0" max="1" value={s[k]} /></label>)}
          {Math.abs(s.pneumonia! - th) < .1 && <p className="warn">Close to the threshold: treat as uncertain.</p>}
          <p>TTA {s.tta ? 'on' : 'off'}, {(s.ms! / 1000).toFixed(1)} s</p>
          <label>Notes<textarea rows={4} value={s.note} onChange={e => patch(s.id, { note: e.target.value })} /></label>
          <button onClick={() => window.print()}>Print report</button>
        </> : <p>{s?.error ?? (s ? `Status: ${s.status}` : 'No image selected.')}</p>}
      </section>

      <section className="card wide">
        <h2>Session history</h2>
        <p>{done.length} analyzed, {done.filter(x => verdict(x) === 'PNEUMONIA').length} pneumonia, {done.filter(x => verdict(x) === 'NORMAL').length} normal</p>
        <select aria-label="Filter results" value={filter} onChange={e => setFilter(e.target.value)}><option>ALL</option><option>PNEUMONIA</option><option>NORMAL</option></select>
        <button disabled={!done.length} onClick={exportCsv}>Export CSV</button>
        <table><tbody>{rows.map(x => <tr key={x.id} className={x.id === sel ? 'on' : ''}>
          <td><img className="thumb" src={x.url} alt="" /></td><td><button onClick={() => setSel(x.id)}>{x.file.name}</button></td><td>{verdict(x)}</td><td>{x.status === 'done' ? pc(x.pneumonia!) : ''}</td></tr>)}</tbody></table>
      </section>
    </main>
  </>
}
