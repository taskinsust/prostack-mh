/* Runs the public all-MiniLM-L6-v2 sentence model (Apache-2.0) in plain JavaScript, on the reader's own device. */
function makeEncoder(meta, buf) {
  const D = 384, H = 12, K = D / H, T = {}, vocab = new Map(meta.vocab.map((w, i) => [w, i]));
  for (const [k, [shape, a, b]] of Object.entries(meta.tensors)) {
    if (shape.length === 1) { T[k] = new Float32Array(buf, a, shape[0]); continue; }
    const [r, c] = shape, s = new Float32Array(buf, a, r), q = new Int8Array(buf, b, r * c);
    if (k.includes("word_emb")) { T[k] = { s, q }; continue; }
    const f = new Float32Array(r * c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) f[i * c + j] = q[i * c + j] * s[i]; T[k] = f;
  }
  const split = t => t.toLowerCase().replace(/[\u2018\u2019]/g, "'").normalize("NFD").replace(/[\u0300-\u036f]/g, "").match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu) || [];
  function tokens(t) {
    const out = [101];
    for (const w of split(t)) { const got = []; let i = 0; while (i < w.length) { let j = w.length, id; while (j > i && (id = vocab.get((i ? "##" : "") + w.slice(i, j))) === undefined) j--; if (j === i) { got.length = 0; got.push(100); break; } got.push(id); i = j; } out.push(...got); }
    return out.slice(0, 127).concat(102);
  }
  function dense(x, n, inD, name) {
    const W = T[name + ".weight"], B = T[name + ".bias"], outD = B.length, y = new Float32Array(n * outD);
    for (let t = 0; t < n; t++) { const o = t * inD; for (let i = 0; i < outD; i++) { let s = B[i], w = i * inD; for (let j = 0; j < inD; j += 4) s += W[w + j] * x[o + j] + W[w + j + 1] * x[o + j + 1] + W[w + j + 2] * x[o + j + 2] + W[w + j + 3] * x[o + j + 3]; y[t * outD + i] = s; } }
    return y;
  }
  function norm(x, n, name) {
    const g = T[name + ".weight"], b = T[name + ".bias"];
    for (let t = 0; t < n; t++) { let m = 0, v = 0; for (let j = 0; j < D; j++) m += x[t * D + j]; m /= D; for (let j = 0; j < D; j++) v += (x[t * D + j] - m) ** 2; v = Math.sqrt(v / D + 1e-12); for (let j = 0; j < D; j++) x[t * D + j] = (x[t * D + j] - m) / v * g[j] + b[j]; }
    return x;
  }
  const erf = x => { const s = x < 0 ? -1 : 1; x = Math.abs(x); const t = 1 / (1 + .3275911 * x); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x)); };
  function embed(text) {
    const ids = tokens(text), n = ids.length, E = T["embeddings.word_embeddings.weight"], P = T["embeddings.position_embeddings.weight"], S = T["embeddings.token_type_embeddings.weight"];
    let x = new Float32Array(n * D);
    for (let t = 0; t < n; t++) for (let j = 0; j < D; j++) x[t * D + j] = E.q[ids[t] * D + j] * E.s[ids[t]] + P[t * D + j] + S[j];
    norm(x, n, "embeddings.LayerNorm");
    for (let l = 0; l < 6; l++) {
      const p = `encoder.layer.${l}.`, q = dense(x, n, D, p + "attention.self.query"), k = dense(x, n, D, p + "attention.self.key"), v = dense(x, n, D, p + "attention.self.value"), c = new Float32Array(n * D), a = new Float64Array(n);
      for (let h = 0; h < H; h++) for (let t = 0; t < n; t++) { let mx = -1e9, z = 0; for (let u = 0; u < n; u++) { let s = 0; for (let j = h * K; j < (h + 1) * K; j++) s += q[t * D + j] * k[u * D + j]; a[u] = s / Math.sqrt(K); if (a[u] > mx) mx = a[u]; } for (let u = 0; u < n; u++) z += a[u] = Math.exp(a[u] - mx); for (let u = 0; u < n; u++) { const w = a[u] / z; for (let j = h * K; j < (h + 1) * K; j++) c[t * D + j] += w * v[u * D + j]; } }
      const o = dense(c, n, D, p + "attention.output.dense"); for (let i = 0; i < o.length; i++) o[i] += x[i]; x = norm(o, n, p + "attention.output.LayerNorm");
      const f = dense(x, n, D, p + "intermediate.dense"); for (let i = 0; i < f.length; i++) f[i] = f[i] * .5 * (1 + erf(f[i] / Math.SQRT2));
      const r = dense(f, n, 4 * D, p + "output.dense"); for (let i = 0; i < r.length; i++) r[i] += x[i]; x = norm(r, n, p + "output.LayerNorm");
    }
    const e = new Float32Array(D); for (let t = 0; t < n; t++) for (let j = 0; j < D; j++) e[j] += x[t * D + j]; let z = 0; for (const u of e) z += u * u; z = Math.sqrt(z); return e.map(u => u / z);
  }
  return { embed, tokens };
}
if (typeof module !== "undefined") module.exports = { makeEncoder };
