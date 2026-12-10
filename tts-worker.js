// Free, on-device neural voices. Runs off the main thread so the page stays smooth.
// Studio = Kokoro (laptops with WebGPU only). Light = Piper (any device).
//
// Piper runs through our own small engine instead of the piper-tts-web helper. The helper
// started a new speech engine and reloaded an 18 MB pronunciation file for every sentence,
// which made phones run hot. It also kept the first voice's model when you switched voices.
// Here each part is loaded once and reused, and only one voice model is kept in memory.
const KOKORO = 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm';
const ORT_DIR = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
const PHON_JS = 'https://cdn.jsdelivr.net/npm/@mintplex-labs/piper-tts-web@1.0.4/dist/piper-o91UDS6e.js';
const PHON_WASM = 'https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize';
const HF = 'https://huggingface.co/diffusionstudio/piper-voices/resolve/main/';
const PATHS = {
  'en_US-lessac-medium': 'en/en_US/lessac/medium/en_US-lessac-medium.onnx',
  'en_US-amy-medium': 'en/en_US/amy/medium/en_US-amy-medium.onnx',
  'en_US-ryan-medium': 'en/en_US/ryan/medium/en_US-ryan-medium.onnx',
  'en_GB-cori-medium': 'en/en_GB/cori/medium/en_GB-cori-medium.onnx',
  'en_GB-alan-medium': 'en/en_GB/alan/medium/en_GB-alan-medium.onnx',
};

let kokoroP = null;
let chain = Promise.resolve(); // one job at a time

function progress(engine, voice) {
  const files = {};
  let last = -1;
  return (p) => {
    if (p && p.total) files[p.file || p.url || 'f'] = [p.loaded || 0, p.total];
    let l = 0, t = 0;
    for (const [a, b] of Object.values(files)) { l += a; t += b; }
    if (!t) return;
    const pct = Math.min(99, Math.round(l / t * 100));
    if (pct === last) return;
    last = pct;
    postMessage({ type: 'progress', engine, voice, pct, mb: Math.round(t / 1e6) });
  };
}

/* ---------- Studio (Kokoro) ---------- */
async function kokoro(voice) {
  if (!kokoroP) {
    kokoroP = (async () => {
      if (!navigator.gpu || !(await navigator.gpu.requestAdapter())) throw new Error('nogpu');
      const { KokoroTTS } = await import(KOKORO);
      return KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', {
        dtype: 'fp32', device: 'webgpu', progress_callback: progress('k', voice),
      });
    })();
    kokoroP.catch(() => { kokoroP = null; });
  }
  return kokoroP;
}

/* ---------- Light (Piper) ---------- */
// Voice files are kept in the browser's private storage (same place and names as before,
// so voices people already downloaded still count).
async function dir() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('piper', { create: true });
}
const fname = (url) => url.split('/').pop();
async function readFile(url) {
  try { return await (await (await dir()).getFileHandle(fname(url))).getFile(); } catch { return null; }
}
async function writeFile(url, blob) {
  try {
    const w = await (await (await dir()).getFileHandle(fname(url), { create: true })).createWritable();
    await w.write(blob); await w.close();
  } catch (e) { console.warn('could not save voice', e); }
}
async function fetchFile(url, onProg) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('download ' + res.status);
  const total = +(res.headers.get('Content-Length') || 0);
  if (!res.body || !onProg) return res.blob();
  const reader = res.body.getReader(), chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); loaded += value.length;
    onProg({ url, loaded, total });
  }
  if (total && loaded < total) throw new Error('download cut short');
  return new Blob(chunks);
}
async function getFile(url, onProg) {
  const have = await readFile(url);
  if (have && have.size > 0) return have;
  const blob = await fetchFile(url, onProg);
  await writeFile(url, blob);
  return blob;
}
async function stored() {
  const out = [];
  try {
    const names = new Set();
    for await (const n of (await dir()).keys()) names.add(n);
    for (const [id, p] of Object.entries(PATHS)) {
      const f = fname(p);
      if (names.has(f) && names.has(f + '.json')) out.push(id);
    }
  } catch {}
  return out;
}

let ortP = null, phonP = null, piperCur = null, piperLoading = null;
function ort() {
  if (!ortP) {
    ortP = import(ORT_DIR + 'esm/ort.wasm-core.min.js').then((m) => {
      const o = m.default || m;
      o.env.wasm.numThreads = 1; // one core: plenty fast for this voice, and keeps phones cool
      o.env.wasm.wasmPaths = ORT_DIR;
      return o;
    });
    ortP.catch(() => { ortP = null; });
  }
  return ortP;
}
// The pronunciation engine (espeak) is loaded once and reused for every sentence.
function phonemizer() {
  if (!phonP) {
    phonP = (async () => {
      const { createPiperPhonemize } = await import(PHON_JS);
      let out = null;
      const mod = await createPiperPhonemize({
        print: (line) => { if (out) out.push(line); },
        printErr: () => {},
        locateFile: (u) => u.endsWith('.wasm') ? PHON_WASM + '.wasm' : u.endsWith('.data') ? PHON_WASM + '.data' : u,
      });
      return (text, lang) => {
        out = [];
        mod.callMain(['-l', lang, '--input', JSON.stringify([{ text }]), '--espeak_data', '/espeak-ng-data']);
        const lines = out; out = null;
        const ids = [];
        for (const l of lines) { try { ids.push(...JSON.parse(l).phoneme_ids); } catch {} }
        return ids;
      };
    })();
    phonP.catch(() => { phonP = null; });
  }
  return phonP;
}
async function piper(voice) {
  if (piperCur && piperCur.voice === voice) return piperCur;
  if (piperLoading && piperLoading.voice === voice) return piperLoading.p;
  const p = (async () => {
    const path = PATHS[voice];
    if (!path) throw new Error('unknown voice');
    const prog = progress('p', voice);
    const [o, , cfgBlob, model] = await Promise.all([
      ort(), phonemizer(), getFile(HF + path + '.json'), getFile(HF + path, prog),
    ]);
    const config = JSON.parse(await cfgBlob.text());
    // only one voice model in memory at a time
    if (piperCur) { try { await piperCur.session.release(); } catch {} piperCur = null; }
    let session;
    try {
      session = await o.InferenceSession.create(new Uint8Array(await model.arrayBuffer()), { executionProviders: ['wasm'] });
    } catch (e) {
      // a download cut short earlier leaves a broken file: delete it and fetch it again once
      const d = await dir();
      for (const u of [HF + path, HF + path + '.json']) { try { await d.removeEntry(fname(u)); } catch {} }
      const fresh = await getFile(HF + path, prog);
      session = await o.InferenceSession.create(new Uint8Array(await fresh.arrayBuffer()), { executionProviders: ['wasm'] });
    }
    piperCur = { voice, session, config, ort: o };
    return piperCur;
  })();
  piperLoading = { voice, p };
  try { return await p; } finally { if (piperLoading && piperLoading.p === p) piperLoading = null; }
}
function wav(pcm, rate) {
  const n = pcm.length, v = new DataView(new ArrayBuffer(44 + n * 2));
  const s = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  s(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); s(8, 'WAVE'); s(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  s(36, 'data'); v.setUint32(40, n * 2, true);
  // same loudness for every voice and sentence (some voices come out much quieter than others)
  let peak = 0; for (let i = 0; i < n; i++) { const a = Math.abs(pcm[i]); if (a > peak) peak = a; }
  const gain = peak > 0.01 ? Math.min(2.5, 0.89 / peak) : 1;
  for (let i = 0, p = 44; i < n; i++, p += 2) { const x = Math.max(-1, Math.min(1, pcm[i] * gain));v.setInt16(p, x < 0 ? x * 32768 : x * 32767, true); }
  return new Blob([v.buffer], { type: 'audio/wav' });
}
async function piperSpeak(voice, text) {
  const P = await piper(voice), phon = await phonemizer();
  const ids = phon(text.trim(), P.config.espeak.voice);
  if (!ids.length) throw new Error('nothing to say');
  const T = P.ort.Tensor, inf = P.config.inference;
  const feeds = {
    input: new T('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
    input_lengths: new T('int64', BigInt64Array.from([BigInt(ids.length)]), [1]),
    scales: new T('float32', Float32Array.from([inf.noise_scale, inf.length_scale, inf.noise_w]), [3]),
  };
  if (Object.keys(P.config.speaker_id_map || {}).length) feeds.sid = new T('int64', BigInt64Array.from([0n]), [1]);
  const r = await P.session.run(feeds);
  const pcm = r.output.data;
  return wav(pcm, P.config.audio.sample_rate);
}

/* ---------- jobs ---------- */
async function run({ id, type, engine, voice, text }) {
  try {
    if (type === 'warm') {
      if (engine === 'k') await kokoro(voice); else await piper(voice);
      postMessage({ id, ok: true });
      return;
    }
    let blob;
    if (engine === 'k') {
      const tts = await kokoro(voice);
      blob = (await tts.generate(text, { voice })).toBlob();
    } else {
      blob = await piperSpeak(voice, text);
    }
    postMessage({ id, blob });
  } catch (e) {
    postMessage({ id, err: String((e && e.message) || e) });
  }
}

let epoch = 0; // the page bumps this when the listener skips, so stale jobs are dropped
const KMODEL = 'https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model.onnx';
async function status(id) {
  let k = false;
  try { k = !!(await (await caches.open('transformers-cache')).match(KMODEL)); } catch {}
  postMessage({ id, k, p: await stored() });
}
onmessage = ({ data }) => {
  if (data.type === 'epoch') { epoch = data.n; return; }
  if (data.type === 'status') { status(data.id); return; }
  chain = chain.then(() => {
    if (data.type === 'gen' && data.epoch !== undefined && data.epoch < epoch) return postMessage({ id: data.id, err: 'stale' });
    return run(data);
  });
};
