/* The trained check, version 0.3. A sentence model reads each sentence, 16 small classifiers look for questionnaire problems,
   and a last classifier compares what they found with the scores. Uses check() from engine.js for the fixed safety rules. */
const LEARNED = (() => {
  const wordsIn = t => (t.toLowerCase().replace(/[\u2018\u2019]/g, "'").match(/[a-z0-9']+/g) || []);
  function sentences(text) { const out = [], re = /[^.!?\n]+[.!?]*/g; let m; while ((m = re.exec(text))) { const s = m[0].trim(); if (/[a-z]/i.test(s)) out.push({ text: s, start: m.index + m[0].indexOf(s) }); } return out; }
  function cues(s) { const t = " " + wordsIn(s).join(" ") + " ", has = r => +r.test(t); return [
    has(/ (not|no|never|nothing|don't|doesn't|didn't|haven't|hasn't|isn't|wouldn't|wasn't) /), has(/^ (i'm not|i don't|i haven't|i never|i've never|i wouldn't|no|there's no) (?!(been able|slept|sleep|eat|eaten|enjoy|want|see|have the|had much)\b)/),
    has(/ (he|she|his|her|him|they|says|told) /), has(/^ (my|our|mum|dad|he|she|her|his) (?!(head|heart|mind|brain|body|chest|stomach|sleep|appetite|mood|clothes|hands|leg|legs|jaw|palms|shoulders|muscles|thoughts|concentration|trousers|arms|hobbies)\b)/), has(/ (i|i'm|i've|me|myself|i'd|i'll) /),
    has(/ (used to|years? ago|last (year|winter|summer|spring)|back then|was|were|had|when i|once|after the|as a (student|teenager|child)) /), has(/ (now|these days|any more|anymore|lately|at the moment|every|always) /), has(/ (stopped|it's back|got through|changed that|behind me|passed|sorted|lifted|fine now|now i do) /)]; }
  const sig = z => 1 / (1 + Math.exp(-z)), dot = (w, x) => { let s = 0; for (let i = 0; i < x.length; i++) s += w[i] * x[i]; return s; };
  const feats = (v, c) => [...v, ...c.map(x => x * .35)];
  function features(ps, any, c, topics) {
    let zero = 0, seen = 0, risk = 0; topics.forEach((t, k) => { const q = Math.max(0, ...ps.map(p => p[k])), sc = c[t.slice(0, 3)][+t.slice(3) - 1]; if (t === "phq9") { risk = sc ? 0 : q; return; } if (sc) seen += q; else zero += q; });
    const P = c.phq.reduce((a, b) => a + b, 0), G = c.gad.reduce((a, b) => a + b, 0), S = any.reduce((a, b) => a + b, 0);
    return [zero, seen, S, Math.max(0, ...any), any.length ? S / any.length : 0, P / 10, G / 10, Math.max(P, G) / 10, risk];
  }
  function run(c, encoder, M, cache = new Map()) {
    const base = check(c), ss = sentences(c.statement).slice(0, 25);
    for (const s of ss) { let v = cache.get(s.text); if (!v) cache.set(s.text, v = feats(encoder.embed(s.text), cues(s.text))); s.p = M.topic.map(w => sig(dot(w, v) + w[v.length])); s.any = sig(dot(M.any, v) + M.any[v.length]); s.near = Math.max(...M.known.map(k => { let q = 0; for (let i = 0; i < k.length; i++) q += k[i] * v[i]; return q / 127; })); }
    const f = features(ss.map(s => s.p), ss.map(s => s.any), c, M.topics), z = M.decide.map(w => dot(w, f) + w[f.length]), mx = Math.max(...z), e = z.map(a => Math.exp(a - mx)), n = e.reduce((a, b) => a + b), pr = e.map(a => a / n), k = pr.indexOf(Math.max(...pr));
    const r9 = M.topics.indexOf("phq9"), safetyWords = base.safetyWords || ss.some(s => s.p[r9] >= M.safety), short = base.nWords < 15, strange = ss.filter(s => s.near < M.familiar).length * 2 > ss.length;
    const found = ss.filter(s => s.any >= .5).map(s => { const o = s.p.map((p, i) => [p, M.topics[i]]).filter(x => x[1] !== "phq9" || x[0] >= M.safety).sort((a, b) => b[0] - a[0]); return { text: s.text, start: s.start, any: s.any, topics: o.filter((x, i) => !i || x[0] >= .5).slice(0, 3).map(x => x[1]) }; });
    const result = short || strange || pr[k] < M.limit ? "not_sure" : M.classes[k];
    return { ...base, result, guess: M.classes[k], confidence: pr[k], probs: pr, short, strange, found, safetyWords, safety: c.phq[8] > 0 || safetyWords, software: base.scoreOnly || safetyWords || result === "words_more" };
  }
  return { sentences, cues, run, feats, features };
})();
if (typeof module !== "undefined") { module.exports = { LEARNED }; global.check = require(__dirname.endsWith("v2") ? "../engine.js" : "./engine.js").check; }
