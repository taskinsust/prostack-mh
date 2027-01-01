{
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const R = new Map(CASES.map(c => [c.id, check(c)])), G = new Map(CASES.map(c => [c.id, MODEL.cases[c.id] && gate(MODEL.cases[c.id], R.get(c.id), MODEL.limit.limit)]));
const HEAD = { words_more: "These don't match", scores_more: "These don't match", not_sure: "Not sure", match: "These match" };
const SHORT = { words_more: "Words say more", scores_more: "Scores say more", not_sure: "Not sure", match: "Match" };
const PHQ = {}, GAD = {}; for (const [s, i, l] of RULES.topics) (s === "phq" ? PHQ : GAD)[i] = l;
let cur = 1, look = "check", set = "20", by = "rules";
const LIST = () => set === "20" ? CASES : CASES500.filter(c => c.part === set), FIND = id => CASES.find(k => k.id === id) || CASES500.find(k => k.id === id);
const NAMES = Object.fromEntries(RULES.topics.map(([s, i, l]) => [s + i, l]));

/* A result of the trained model in the same shape as the checklist's, so the same page can show either. */
function learnedView(c, m) {
  const b = check(c), found = [], topics = [], seen = new Map();
  for (const f of m.found) for (const t of f.topics) { const scale = t.slice(0, 3), item = +t.slice(3), hit = { scale, item, start: f.start, end: f.start + f.text.length, text: f.text }; found.push(hit); if (!seen.has(t)) { const o = { scale, item, label: NAMES[t], score: c[scale][item - 1], phrases: [hit] }; seen.set(t, o); topics.push(o); } }
  const zero = topics.filter(t => t.score === 0 && t.scale + t.item !== "phq9"), n = m.found.length, sen = k => k + (k === 1 ? " sentence" : " sentences");
  const reason = m.short ? `Too short to judge: ${b.nWords} words, and at least 15 are needed.` : m.strange ? "Most of this isn't like anything the model learned from, so it won't guess." : m.result === "not_sure" ? `Its best guess was \u201c${SHORT[m.guess].toLowerCase()}\u201d, at ${Math.round(m.confidence * 100)}% confidence. It needs ${Math.round(LEARNED_INFO.limit * 100)}%.`
    : m.result === "words_more" ? `${sen(n)} sounded like a current problem${zero.length ? `, and ${zero.length === 1 ? "one of those topics was" : "some of those topics were"} scored 0` : ", more than these scores suggest"}.` : m.result === "scores_more" ? `The scores are raised, but ${n ? "only " + sen(n) : "no sentence"} sounded like a current problem.` : n ? "The problems it found fit with the scores." : "Low scores, and no sentence sounded like a current problem.";
  return { ...b, ...m, reason, found, topics, zero, ignored: [], learned: true };
}

/* ---------- pieces shared by the case view and the review ---------- */
function marked(c, r, mode) {
  const n = c.statement.length, tag = Array(n).fill(null);
  if (mode === "check") for (const f of r.found) { const zero = c[f.scale][f.item - 1] === 0; for (let i = f.start; i < f.end; i++) if (!tag[i] || zero) tag[i] = zero ? "zero" : "yes"; }
  if (mode === "model") for (const [s, w, v] of MODEL.cases[c.id].words) if (Math.abs(v) >= .03) for (let i = s; i < s + w.length; i++) tag[i] = v;
  let out = "", i = 0;
  while (i < n) { let j = i; while (j < n && tag[j] === tag[i]) j++; const t = esc(c.statement.slice(i, j)), k = tag[i];
    out += k === null ? t : typeof k === "number" ? `<mark style="background:color-mix(in srgb,var(${k > 0 ? "--dep" : "--anx"}) ${Math.round(Math.min(60, 14 + Math.abs(k) * 230))}%,transparent)" title="${k > 0 ? "Towards depression" : "Towards anxiety"}">${t}</mark>` : `<mark class="${k}">${t}</mark>`; i = j; }
  return out;
}
function scale(c, r, s, name, max, clash) {
  const total = r[s], labels = s === "phq" ? PHQ : GAD, hit = new Set(clash ? r.zero.map(t => t.scale + t.item) : []);
  if (clash && r.safetyWords && c.phq[8] === 0) hit.add("phq9");
  return `<div class="tot"><strong>${total}</strong><span>of ${max} on ${name}<br><span class="soft small">${r[s + "Band"]}</span></span></div><div class="track" title="The line marks the usual cut-off, 10"><i style="width:${total / max * 100}%"></i><u style="left:${10 / max * 100}%"></u></div>` +
    c[s].map((v, i) => { const h = hit.has(s + (i + 1)), t = r.topics.find(t => t.scale === s && t.item === i + 1); return `<div class="item ${h ? "clash" : ""}"><span>${esc(labels[i + 1])}${h ? `<em>But says: \u201c${esc(t.phrases[0].text.length > 70 ? t.phrases[0].text.slice(0, 67) + "\u2026" : t.phrases[0].text)}\u201d</em>` : ""}</span><span>${v}</span></div>`; }).join("");
}
function safety(c, r) {
  if (!r.safety) return ""; const a = c.phq[8], w = r.safetyWords;
  return `<div class="verdict safe" role="alert"><h2>Safety concern: check this first</h2><p>${a && w ? "The self-harm question was scored " + a + ", and the words mention it too." : a ? "The self-harm question was scored " + a + ", but the statement doesn't mention it." : "The words suggest thoughts of self-harm, but that question was scored 0."} This alert always shows, whatever else the software finds.</p></div>`;
}
function verdict(r, tag = "h1") {
  const cls = /more/.test(r.result) ? "bad" : r.result === "not_sure" ? "unsure" : "", lead = { words_more: "The words say more than the scores. ", scores_more: "The scores say more than the words. " }[r.result] || "";
  const quiet = r.safety && r.result === "match";
  return `<div class="verdict ${cls}"><${tag}>${quiet ? "No mismatch on the other questions" : HEAD[r.result]}</${tag}><p>${lead}${esc(r.reason)}</p></div>`;
}

/* ---------- 1 and 3: the case view ---------- */
function drawCase() {
  const c = FIND(cur), r = by === "model" ? learnedView(c, SAVED[cur]) : check(c), m = MODEL.cases[cur], g = G.get(cur), L = LIST(); if (!m) look = "check";
  for (const x of $("by").children) x.setAttribute("aria-pressed", x.dataset.by === by); $("set").value = set;
  $("sel").value = cur; $("prev").disabled = cur === L[0].id; $("next").disabled = cur === L[L.length - 1].id;
  const model = !m ? "" : `<div class="model"><h2>Does it sound more like anxiety or depression?</h2>` + (g.declined
    ? `<p><strong>Not sure.</strong> ProStack-MH's answer is held back for ${g.reasons.length === 1 ? "this reason" : "these reasons"}:</p><ul>${g.reasons.map(([a, b]) => `<li><strong>${esc(a)}.</strong> ${esc(b)}</li>`).join("")}</ul>`
    : `<p><strong>More like ${g.label} forum posts.</strong> Model confidence ${Math.round(g.confidence * 100)}%.</p><div><div class="lean" role="img" aria-label="Model leaning"><i style="left:${m.stack * 100}%"></i></div><div class="ends"><span>Anxiety</span><span>Depression</span></div></div>`) +
    `<p class="small soft">ProStack-MH learned from online forum posts, not clinic patients. It compares wording. It can't tell whether someone is unwell or how severe it is.</p></div>`;
  $("case").innerHTML = safety(c, r) + verdict(r) + `<div class="two"><div><h2>What the form says</h2><p class="soft small">Answers for the last two weeks, 0 to 3. The line marks the usual cut-off, 10.</p>${scale(c, r, "phq", "the PHQ-9 (depression)", 27, true)}${scale(c, r, "gad", "the GAD-7 (anxiety)", 21, true)}</div>
    <div><h2>What the person says</h2><p class="soft small">${esc(c.who)}. Invented${set === "20" ? "" : ", assembled by a program, so some read oddly"}.</p><blockquote>${marked(c, r, look)}</blockquote>
    ${m ? `<div class="key"><div class="seg" role="group" aria-label="Which words to highlight"><button data-look="check" aria-pressed="${look === "check"}">${by === "model" ? "Trained model" : "Checklist words"}</button><button data-look="model" aria-pressed="${look === "model"}">ProStack-MH words</button></div></div>` : ""}
    <p class="key">${look === "check" ? (r.found.length ? (r.learned ? "Yellow: a sentence that sounded like a current problem. Red underline: its topic was scored 0." : "Yellow: matches a questionnaire topic. Red underline: that topic was scored 0.") : (r.learned ? "No sentence sounded like a current problem." : "No checklist words were found in this statement.")) + (r.ignored.length ? ` Ignored as ruled out: ${r.ignored.map(f => "\u201c" + esc(f.text) + "\u201d").join(", ")}.` : "") : `<span style="color:var(--anx);font-weight:600">Blue</span> pushed the model towards anxiety, <span style="color:var(--dep);font-weight:600">purple</span> towards depression. Darker means stronger.`}</p>${model}<p class="key">Draft expected answer: ${SHORT[c.expected].toLowerCase()}. Not reviewed by a clinician.</p></div></div>`;
}

/* ---------- 2: scores alone against both ---------- */
function drawCompare() {
  const t = { score: { c: 0, m: 0, f: 0 }, soft: { c: 0, m: 0, f: 0 } }, judged = CASES.filter(c => c.follow !== "unclear"), need = judged.filter(c => c.follow === "yes").length, fine = judged.length - need;
  const cell = (f, flag) => f === "unclear" ? (flag ? "Flagged" : "Not flagged") : f === "yes" ? (flag ? "Caught" : "Missed") : flag ? "False alarm" : "Correctly quiet";
  for (const c of judged) { const r = R.get(c.id); for (const [n, x] of [["score", r.scoreOnly], ["soft", r.software]]) { if (c.follow === "yes") t[n][x ? "c" : "m"]++; else if (x) t[n].f++; } }
  const agree = CASES.filter(c => R.get(c.id).result === c.expected).length, held = [...G.values()].filter(g => g && g.declined).length;
  const bar = (name, k) => `<div class="bar"><strong>${name}</strong><div><span style="width:${k.c / need * 100}%">${k.c} caught</span><span class="m" style="width:${k.m / need * 100}%">${k.m} missed</span></div><span style="font-size:15px;background:none;color:inherit;display:block;font-weight:400">${k.f} false alarm${k.f === 1 ? "" : "s"} among the ${fine} cases that need no follow-up</span></div>`;
  const cls = s => /Missed|False/.test(s) ? ' class="miss"' : "";
  const X = TESTS.test100, Y = TESTS.typed30, sc = X["scores alone"], mo = X.model, tb = z => ({ c: z.caught, m: z.need - z.caught, f: z.false_alarms }), tbar = (name, z) => `<div class="bar"><strong>${name}</strong><div><span style="width:${z.caught / z.need * 100}%">${z.caught} caught</span><span class="m" style="width:${(1 - z.caught / z.need) * 100}%">${z.need - z.caught} missed</span></div><span style="font-size:15px;background:none;color:inherit;display:block;font-weight:400">${z.false_alarms} false alarm${z.false_alarms === 1 ? "" : "s"} among the ${z.fine} that need no follow-up</span></div>`;
  $("typedhit").textContent = `${Y.model.caught} of the ${Y.model.need}`;
  const row = (n, z) => ["scores alone", "rules 0.1", "model"].map((k, i) => `<tr><td data-l="Statements">${i ? "" : `<strong>${n}</strong>`}</td><td data-l="Method">${["Scores alone", "Phrase checklist 0.1", "Trained model 0.3"][i]}</td><td data-l="Caught">${z[k].caught} of ${z[k].need}</td><td data-l="False alarms">${z[k].false_alarms} of ${z[k].fine}</td><td data-l="Right / wrong / not sure">${i ? `${z[k].right} / ${z[k].wrong} / ${z[k].not_sure}` : "Can't compare"}</td></tr>`).join("");
  $("v-compare").innerHTML = `<h1>On 100 test cases, reading the words too caught ${mo.caught} of ${mo.need}. Scores alone caught ${sc.caught}</h1><p style="max-width:70ch;margin-top:12px"><strong>Everyday typing is much harder: it caught ${Y.model.caught} of ${Y.model.need}.</strong> The test cases use wording the model never saw, but they were built the same way as its training cases. The typed statements are closer to how people really write.</p>
    <div class="cols" style="margin-bottom:10px"><div><h2>100 test cases</h2><div class="bars">${tbar("Scores alone", sc)}${tbar("Trained model, scores and words", mo)}</div></div><div><h2>30 typed statements, all with low scores</h2><div class="bars">${tbar("Scores alone", Y["scores alone"])}${tbar("Trained model, scores and words", Y.model)}</div></div></div>
    <table class="stack"><thead><tr><th>Statements</th><th>Method</th><th>Caught</th><th>False alarms</th><th>Match result: right / wrong / not sure</th></tr></thead><tbody>${row("100 test cases", X)}${row("30 typed statements", Y)}${row("First 20 cases", TESTS.first20)}</tbody></table>
    <div class="cols"><div><h3>What this does and doesn't show</h3><ul><li>All cases, answers and training sentences came from one author. The results show how the software behaves, not that it works on real patients.</li><li>Scores alone miss some cases by design: ${sc.need - sc.caught} of the ${sc.need} were built with low scores.</li><li>No clinician has confirmed the expected answers.</li><li>The model noticed self-harm wording in 5 of the 7 test cases that had it, so it can't be relied on for safety.</li></ul></div>
    <div><h3>What changed between versions</h3><ul><li>Model 0.2 was tested first: 49 of 60 caught with 1 false alarm, but only 4 of 15 typed statements.</li><li>62 sentences were then added to its training, and version 0.3 was tested on the same sets. So the 0.3 numbers aren't a completely fresh test, least of all for the typed statements.</li><li>Tuning stopped there.</li></ul></div>
    <div><h3>How a case is flagged</h3><ul><li><strong>Scores alone:</strong> either total is 10 or more, or the self-harm question is above 0.</li><li><strong>Scores and words:</strong> the same, plus words that say more than the scores or mention self-harm.</li><li>\u201cNot sure\u201d doesn't count as a catch.</li></ul></div></div>
    <h2 style="margin-top:40px">The first run: phrase checklist on the first 20 cases</h2><p style="max-width:70ch;margin-top:8px">The checklist was locked before these cases were written, and this result hasn't been changed since. It caught ${t.soft.c} of ${need}, against ${t.score.c} for scores alone, with ${t.soft.f} false alarms.</p>
    <div class="bars">${bar("Scores alone", t.score)}${bar("Phrase checklist, scores and words", t.soft)}</div><p class="small soft">The match result agreed with the draft answer in ${agree} of ${CASES.length}. ProStack-MH's anxiety-or-depression answer was held back in ${held} of ${CASES.length}. ${CASES.length - judged.length} judgement calls are left out of the bars.</p>
    <table class="stack"><thead><tr><th>Case</th><th>Needs follow-up?</th><th>Scores alone</th><th>Scores and words</th><th>Match result</th><th>Draft answer</th></tr></thead><tbody>${CASES.map(c => { const r = R.get(c.id), a = cell(c.follow, r.scoreOnly), b = cell(c.follow, r.software), ok = r.result === c.expected; return `<tr><td data-l="Case"><a href="#cases" data-go="${c.id}">${c.id}. ${esc(c.theme)}</a></td><td data-l="Follow-up?">${{ yes: "Yes", no: "No", unclear: "Judgement call" }[c.follow]}</td><td data-l="Scores alone"${cls(a)}>${a}</td><td data-l="Scores and words"${cls(b)}>${b}</td><td data-l="Match result"${ok ? "" : ' class="miss"'}>${SHORT[r.result]}</td><td data-l="Draft answer">${SHORT[c.expected]}</td></tr>`; }).join("")}</tbody></table>`;
}

/* ---------- 4: clinician review, blinded until each answer is locked ---------- */
const KEY = "words-scores-review-v1", ORDER = [7, 13, 2, 16, 11, 4, 19, 1, 15, 9, 18, 6, 14, 3, 17, 12, 5, 20, 8, 10];
const blank = () => ({ on: false, at: 0, role: "", ans: {}, rules: "", started: "" });
let S = blank(); try { S = Object.assign(S, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch {} };
const now = () => new Date().toISOString();
const Q = { match: ["Do the words match the scores?", [["match", "They match"], ["words_more", "Words say more"], ["scores_more", "Scores say more"], ["not_sure", "Not sure"]]], follow: ["Would you follow up with this person?", [["yes", "Yes"], ["no", "No"], ["unclear", "Can't tell"]]], real: ["Is the case realistic?", [["yes", "Yes"], ["edit", "Needs changes"], ["no", "No"]]], agree: ["Do you agree with the software?", [["agree", "Agree"], ["partly", "Partly"], ["disagree", "Disagree"]]] };
const ask = (k, v, dis) => `<fieldset ${dis ? "disabled" : ""}><legend>${Q[k][0]}</legend><div class="opts">${Q[k][1].map(([a, b]) => `<label><input type="radio" name="${k}" value="${a}" ${v === a ? "checked" : ""}>${b}</label>`).join("")}</div></fieldset>`;
const say = (k, v) => (Q[k][1].find(x => x[0] === v) || [, "-"])[1];
function drawReview() {
  $("nav").hidden = S.on && S.at < ORDER.length; const box = $("v-review"), done = ORDER.filter(i => S.ans[i] && S.ans[i].agree).length;
  if (!S.on) { box.innerHTML = `<div class="rev"><h1>Review 20 cases before you see what the software said</h1><p style="margin-top:14px">You read each fictional case and give your own view. That answer is then locked, the software's result appears, and you say whether you agree. It has no right answers built in, and disagreement is the most useful part.</p>
    <p style="margin-top:12px"><strong>For a fair review, don't open the other pages first.</strong> They show the software's results.</p>
    <p style="margin-top:12px">Your answers stay in this browser until you download them. Don't enter anything about a real patient.</p><div style="margin-top:20px;max-width:420px"><label for="role"><strong>Your role</strong> (optional, no name needed)</label><input type="text" id="role" value="${esc(S.role)}" placeholder="Psychologist, 8 years"></div>
    <div class="acts"><button class="main" data-r="start">${Object.keys(S.ans).length ? "Continue the review" : "Start the review"}</button>${Object.keys(S.ans).length ? `<button data-r="end">Go to download</button>` : ""}</div></div>`; return; }
  if (S.at >= ORDER.length) { const a = Object.values(S.ans).filter(x => x.agree); box.innerHTML = `<div class="rev"><h1>${done === ORDER.length ? "Thank you. The review is finished" : `${done} of ${ORDER.length} cases reviewed`}</h1><p style="margin-top:14px">You agreed with the software on ${a.filter(x => x.agree === "agree").length}, partly on ${a.filter(x => x.agree === "partly").length}, and disagreed on ${a.filter(x => x.agree === "disagree").length}.</p>
    <div style="margin-top:20px"><label for="rulesnote"><strong>Anything to change in the checklist?</strong> Phrases to add or remove, or limits that seem wrong. <a href="#rules" style="color:inherit">See the checklist</a></label><textarea id="rulesnote" rows="5">${esc(S.rules)}</textarea></div>
    <div class="acts"><button class="main" data-r="csv">Download as a spreadsheet file</button><button data-r="copy">Copy answers</button>${done < ORDER.length ? `<button data-r="resume">Finish the remaining cases</button>` : ""}<button data-r="clear">Delete my answers</button></div><p id="msg" class="small" style="margin-top:12px" role="status"></p></div>`; return; }
  const id = ORDER[S.at], c = CASES.find(k => k.id === id), r = R.get(id), a = S.ans[id] || {}, lock = !!a.locked;
  box.innerHTML = `<div class="soft small">Case ${S.at + 1} of ${ORDER.length}</div><div class="prog"><i style="width:${S.at / ORDER.length * 100}%"></i></div>${lock ? safety(c, r) + verdict(r, "h2") : ""}
    <div class="two" style="margin-top:12px"><div><h2>What the person says</h2><p class="soft small">${esc(c.who)}. Invented.</p><blockquote>${lock ? marked(c, r, "check") : esc(c.statement)}</blockquote></div><div><h2>What the form says</h2>${scale(c, r, "phq", "the PHQ-9 (depression)", 27, lock)}${scale(c, r, "gad", "the GAD-7 (anxiety)", 21, lock)}</div></div>
    <form id="rf" class="rev">${lock ? `<p style="margin-top:24px"><strong>Your locked answer:</strong> ${say("match", a.match)}. Follow up: ${say("follow", a.follow)}. Realistic: ${say("real", a.real)}.</p>${ask("agree", a.agree)}<div style="margin-top:20px"><label for="why"><strong>Why?</strong> (optional)</label><textarea id="why" rows="3">${esc(a.why || "")}</textarea></div>`
      : ask("match", a.match) + ask("follow", a.follow) + ask("real", a.real) + `<div style="margin-top:20px"><label for="note"><strong>Notes</strong> (optional): what you noticed, or what to change in the case</label><textarea id="note" rows="3">${esc(a.note || "")}</textarea></div>`}
    <div class="acts"><button class="main" type="submit">${lock ? (S.at + 1 === ORDER.length ? "Finish" : "Next case") : "Lock my answer and show the software's result"}</button><button type="button" data-r="leave">Pause</button></div><p id="msg" class="small" role="status" style="margin-top:10px;color:var(--red)"></p></form>`;
}
function rows() {
  const H = ["case", "theme", "role", "clinician_match", "clinician_follow_up", "realistic", "case_notes", "software_match", "software_flagged", "agreement", "agreement_notes", "locked_at", "rules_version"], out = [H];
  for (const id of [...ORDER].sort((a, b) => a - b)) { const a = S.ans[id]; if (!a || !a.locked) continue; const c = CASES.find(k => k.id === id), r = R.get(id); out.push([id, c.theme, S.role, a.match, a.follow, a.real, a.note || "", r.result, r.software ? "yes" : "no", a.agree || "", a.why || "", a.locked, RULES.version]); }
  if (S.rules) out.push(["checklist_feedback", "", S.role, "", "", "", S.rules, "", "", "", "", "", RULES.version]);
  return out.map(l => l.map(v => { v = String(v); if (/^[=+\-@\t]/.test(v)) v = "'" + v; return '"' + v.replace(/"/g, '""') + '"'; }).join(",")).join("\r\n");
}
async function download() {
  const name = "words-and-scores-review.csv", text = "\ufeff" + rows();
  try { if (window.claude && window.claude.use) { const d = await window.claude.use("downloads"); if (!d) throw 0; await d.save({ filename: name, data: new Blob([text], { type: "text/csv" }) }); }
    else { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
    $("msg").textContent = "Saved as " + name + "."; } catch { $("msg").textContent = "The file wasn't saved. Use Copy answers and paste them into an email instead."; }
}
let sure = false;
$("v-review").addEventListener("click", async e => { const k = e.target.dataset && e.target.dataset.r; if (!k) return; const first = ORDER.findIndex(i => !(S.ans[i] && S.ans[i].agree));
  if (k === "start") { S.role = $("role").value.trim(); S.started = S.started || now(); S.on = true; S.at = first < 0 ? ORDER.length : first; }
  if (k === "end") { S.on = true; S.at = ORDER.length; } if (k === "resume") S.at = first; if (k === "leave") { keep(); S.on = false; }
  if (k === "csv") return download(); if (k === "copy") { try { await navigator.clipboard.writeText(rows()); $("msg").textContent = "Copied."; } catch { $("msg").textContent = "Copying was blocked by the browser."; } return; }
  if (k === "clear") { if (!sure) { sure = true; e.target.textContent = "Press again to delete"; return; } S = blank(); sure = false; }
  save(); drawReview(); scrollTo(0, 0); });
function keep() { const id = ORDER[S.at]; if (id === undefined) return; const f = $("rf"); if (!f) return; const a = S.ans[id] = S.ans[id] || {}; for (const k of ["match", "follow", "real", "agree"]) { const x = f.querySelector(`[name=${k}]:checked`); if (x) a[k] = x.value; } if ($("note")) a.note = $("note").value; if ($("why")) a.why = $("why").value; save(); }
$("v-review").addEventListener("input", e => { if (e.target.id === "rulesnote") { S.rules = e.target.value; save(); } else if (e.target.id === "role") { S.role = e.target.value; save(); } else keep(); });
$("v-review").addEventListener("submit", e => { e.preventDefault(); keep(); const a = S.ans[ORDER[S.at]] || {};
  if (!a.locked) { if (!(a.match && a.follow && a.real)) { $("msg").textContent = "Answer the three questions first."; return; } a.locked = now(); } else { if (!a.agree) { $("msg").textContent = "Say whether you agree first."; return; } S.at++; }
  save(); drawReview(); scrollTo(0, 0); });

/* ---------- how it decides ---------- */
function drawRules() {
  const L = MODEL.limit, pc = x => (x * 100).toFixed(1) + "%", plain = p => p.replace(/\(\?:/g, "(").replace(/\\w\+ ?/g, "… ").replace(/\\\./g, ".").replace(/\)\?/g, ")*").replace(/\|/g, " / ").replace(/\?/g, "").replace(/\{0,2\}/g, "*");
  $("v-rules").innerHTML = `<h1>Two ways to check for a mismatch, and one separate second opinion</h1>
    <div class="cols"><div><h3>Phrase checklist, version ${RULES.version}</h3><p style="margin-top:8px">Looks for listed phrases and compares them with the answers. Every step can be read below.</p></div><div><h3>Trained model, version ${LEARNED_INFO.version}</h3><p style="margin-top:8px">Learned from 400 invented cases what each problem sounds like, so it can recognise wording that isn't on a list. This is what checks the statements people type.</p></div><div><h3>ProStack-MH</h3><p style="margin-top:8px">Says whether wording sounds more like anxiety or depression posts. It doesn't look at scores, wasn't retrained, and has saved results for the first 20 cases only.</p></div></div>
    <h2 style="margin-top:36px">How the trained model decides</h2><div class="cols" style="margin-top:14px"><div><h3>1. Reads each sentence</h3><p style="margin-top:8px">A public language model, all-MiniLM-L6-v2, turns the sentence into numbers that capture its meaning. Simple cues mark denials, the past and other people.</p></div><div><h3>2. Looks for current problems</h3><p style="margin-top:8px">One small classifier for each of the 16 questions on the two forms, and one for \u201cany problem at all\u201d.</p></div><div><h3>3. Compares with the scores</h3><p style="margin-top:8px">A last classifier weighs what was found against the answers. It says \u201cnot sure\u201d under ${Math.round(LEARNED_INFO.limit * 100)}% confidence, under 15 words, or when most sentences are unlike its training.</p></div></div>
    <p class="small soft" style="margin-top:14px;max-width:80ch">In cross-validation on its training cases it was right in ${Math.round(LEARNED_INFO.cv.accuracy * 100)}%. The confidence limit is the lowest that gave at least 98% there. Those cases are tidier than real speech, so its confidence is often too high on typed text.</p>
    <h2 style="margin-top:36px">How the phrase checklist decides</h2><div class="cols" style="margin-top:14px"><div><h3>When they don't match</h3><ul><li>The words describe ${RULES.contradictions} or more problems that were scored 0.</li><li>The words describe ${RULES.topicsMany} or more problems on one form, but its total is under ${RULES.minimal}.</li><li>A total is ${RULES.cutoff} or more, but the words mention none of the listed problems.</li></ul></div>
    <div><h3>When it says \u201cnot sure\u201d</h3><ul><li>The statement has fewer than ${RULES.minWords} words.</li><li>One problem is described but was scored 0.</li><li>Two problems are described with a total under ${RULES.minimal}, or ${RULES.topicsMany} with a total under ${RULES.cutoff}.</li></ul></div>
    <div><h3>What always raises an alert</h3><ul><li>Any answer above 0 on the PHQ-9 self-harm question.</li><li>Any listed self-harm phrase in the words.</li></ul></div>
    <div><h3>When ProStack-MH's answer is held back</h3><p style="margin-top:8px">This gate is adapted from TSD-Net, a published method for medical images that declines to answer and says why. The TSD-Net model itself isn't used.</p><ul><li><strong>Unfamiliar text:</strong> too short, or no anxiety or depression words were found.</li><li><strong>Low reliability:</strong> its two models disagree, or confidence is under ${Math.round(L.limit * 100)}%.</li><li><strong>Fragile answer:</strong> it flips when words like \u201canxiety\u201d are hidden.</li></ul></div>
    <div><h3>Where the ${Math.round(L.limit * 100)}% limit comes from</h3><p style="margin-top:8px">It is the lowest limit that reached at least 95% accuracy on the validation forum posts: ${pc(L.validation_accuracy_accepted)} on ${L.validation_accepted} of ${L.validation_posts} posts, against ${pc(L.accuracy_without_gate)} on all of them. Those posts also helped shape the project, so this may be optimistic. Clinic patients would differ.</p></div>
    <div><h3>Known weak spots</h3><ul><li>It misses indirect wording, sarcasm, body-focused descriptions and limited English.</li><li>It can't tell who is being described, or whether a problem is over.</li><li>The statements have no title, while ProStack-MH learned from posts that do.</li></ul></div></div>
    <h2 style="margin-top:36px">The checklist, version ${RULES.version}</h2><p class="soft small">A phrase is ignored if a word like \u201cnot\u201d or \u201cno\u201d comes just before it. * marks optional parts.</p><table class="stack"><thead><tr><th>Question</th><th>Topic</th><th>Phrases</th></tr></thead><tbody>${RULES.topics.map(([s, i, l, p]) => `<tr><td data-l="Question">${s === "phq" ? "PHQ-9" : "GAD-7"}, ${i}</td><td data-l="Topic">${esc(l)}</td><td data-l="Phrases" class="small">${p.map(x => esc(plain(x))).join("; ")}</td></tr>`).join("")}</tbody></table>`;
}

/* ---------- try your own: everything runs on this device ---------- */
const HELP = /suicid|kill(ing)? my ?self|(hurt|harm|cut)(ing)? my ?self|self.?harm|end(ing)? (it all|my (own )?life|things for good)|take my (own )?life|(want|wish|like|hoping|ready|going) to (die|be dead)|wish i (was|were|wasn't|weren't) (dead|here|alive|gone|born)|(don't|dont|do not|didn't|not) (want|wanna|wish) to (wake up|be here|be alive|live|exist|go on|keep living)|(no|not? see an?y?|don't see (a|any|the)) (reason|point)( to| in| of)? (keep |go(ing)? on |be(ing)? )?(liv|alive|here)|better off (if i|without me|dead)|(happier|easier|better|cope|manage) (if i (was|were|wasn't|weren't)|without me)|(hoping|hope|wish) i (won't|don't|didn't|wouldn't|never) wake|disappear for good|not be in this world|think(ing)? (about|of) (dying|death)|life (isn't|is not|isnt) worth/i;
const LOWS = { phq: [0,1,0,1,0,0,0,0,0], gad: [0,0,1,0,0,0,0] }, EGS = ["I put low numbers because I didn't want a fuss. I haven't slept properly in weeks. I cry on the way home most days. I can't stop going over everything I've done wrong.", "It's been hard to keep up. I haven't slept properly in weeks, I cry on the way home, and I can't stop going over everything I've done wrong.", "My brother is the one who can't sleep, not me. I'm eating well, work is going fine, and we're all looking forward to a week at the coast."];
const COMMON = new Set("i the a and to of it my is in that was for but on with not have be so me at this just all feel what when can i'm don't it's i've are you had do like about up".split(" ")); let eg = 0, engine = null, own = null;
$("qs").innerHTML = [["phq", "PHQ-9 (depression)", PHQ, 9], ["gad", "GAD-7 (anxiety)", GAD, 7]].map(([k, n, l, m]) => `<h3 style="margin:14px 0 6px;display:flex;justify-content:space-between">${n}<span id="t${k}"></span></h3>` + Array.from({ length: m }, (_, i) => `<div class="q" role="radiogroup" aria-label="${esc(l[i + 1])}"><span>${esc(l[i + 1])}</span><div>${[0, 1, 2, 3].map(v => `<label><input type="radio" name="${k}${i}" value="${v}" ${v ? "" : "checked"}><span>${v}</span></label>`).join("")}</div></div>`).join("")).join("");
const answers = () => Object.fromEntries([["phq", 9], ["gad", 7]].map(([k, m]) => [k, Array.from({ length: m }, (_, i) => +document.querySelector(`[name=${k}${i}]:checked`).value)]));
const setAnswers = a => { for (const k of ["phq", "gad"]) a[k].forEach((v, i) => document.querySelector(`[name=${k}${i}][value="${v}"]`).checked = true); };
function problem(t) { const w = wordsOf(t), n = w.length; return n < 15 ? `Write at least 15 words. You have ${n}.` : n > 150 ? `Keep it to 150 words. You have ${n}.` : /\S+@\S+\.\S+|https?:|www\./i.test(t) || (t.match(/\d/g) || []).length >= 7 ? "Take out email addresses, links and long numbers." : w.filter(x => COMMON.has(x)).length / n < .15 ? "This check only works in English sentences." : ""; }
function typing() { const n = wordsOf($("own").value).length; $("cnt").innerHTML = `<b class="${n > 150 ? "no" : ""}">${n}</b> of 15 to 150 words`; const a = answers(); $("tphq").textContent = sum(a.phq); $("tgad").textContent = sum(a.gad);
  const h = HELP.test($("own").value.replace(/[\u2018\u2019]/g, "'")) || a.phq[8] > 0; if (h !== !!$("helpbox").firstChild) $("helpbox").innerHTML = h ? `<div class="help"><strong>If any of this is about you, please talk to someone now.</strong> In the US, call or text 988 at any hour, or call 911 if you're in danger. Elsewhere, call your local emergency number. This page can't help and nobody sees what you type.</div>` : ""; }
async function loadEngine() {
  if (engine) return engine; $("bar").hidden = false; const total = 22728048;
  const [a, b] = await Promise.all(["minilm.json", "learned.json"].map(async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r.json(); })), r = await fetch("minilm.bin"); if (!r.ok) throw Error("minilm.bin");
  const rd = r.body.getReader(), buf = new Uint8Array(total); let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; buf.set(value, n); n += value.length; $("bar").value = n / total * 100; $("goMsg").textContent = `Loading the model, once per visit: ${(n / 1e6).toFixed(0)} of 23 MB`; }
  if (n !== total) throw Error("size"); $("bar").hidden = true; return engine = { enc: makeEncoder(a, buf.buffer), M: b, cache: new Map() };
}
let busy = false;
$("go").onclick = async () => { if (busy) return; const text = $("own").value.trim(), p = problem(text), msg = $("goMsg"); if (p) { msg.textContent = p; return; } if (!$("madeup").checked) { msg.textContent = "Tick the box to confirm that it's made up."; return; }
  busy = true; $("go").disabled = true; const c = { ...answers(), statement: text, who: "" };
  try { const e = await loadEngine(); msg.textContent = "Reading the sentences\u2026"; for (const s of LEARNED.sentences(text).slice(0, 25)) { if (!e.cache.has(s.text)) { await new Promise(r => setTimeout(r)); e.cache.set(s.text, LEARNED.feats(e.enc.embed(s.text), LEARNED.cues(s.text))); } }
    const m = LEARNED.run(c, e.enc, e.M, e.cache); if (HELP.test(text.replace(/[\u2018\u2019]/g, "'"))) m.safetyWords = m.safety = true; const r = learnedView(c, m); msg.textContent = "";
    $("out").innerHTML = safety(c, r) + verdict(r, "h2") + `<div class="two"><div><h3>What the model noticed</h3><blockquote>${marked(c, r, "check")}</blockquote><p class="key">${r.found.length ? "Yellow: a sentence that sounded like a current problem. Red underline: its topic was scored 0." : "No sentence sounded like a current problem."}</p></div><div><h3>Topics it heard</h3>${r.topics.length ? r.topics.map(t => `<div class="item ${t.score === 0 ? "clash" : ""}"><span>${esc(t.label)}</span><span>scored ${t.score}</span></div>`).join("") : "<p>None.</p>"}<p class="key">Topics are guesses and often land on a neighbouring one. This is a demonstration, not an assessment. It misses more than half of the problems in everyday wording.</p></div></div>`;
    $("out").scrollIntoView({ block: "start" });
  } catch (x) { $("bar").hidden = true; msg.textContent = "The model couldn't be loaded. Check your connection and press Check it again."; } busy = false; $("go").disabled = false; };
$("v-try").addEventListener("input", () => { typing(); $("out").innerHTML = ""; });
$("eg").onclick = () => { $("own").value = EGS[eg++ % EGS.length]; setAnswers(LOWS); $("madeup").checked = true; $("out").innerHTML = ""; $("goMsg").textContent = ""; typing(); };
$("clr").onclick = () => { $("own").value = ""; setAnswers({ phq: Array(9).fill(0), gad: Array(7).fill(0) }); $("madeup").checked = false; $("out").innerHTML = ""; $("goMsg").textContent = ""; if (engine) engine.cache.clear(); typing(); };
typing();

/* ---------- navigation ---------- */
const VIEWS = ["cases", "try", "compare", "review", "rules", "kit"]; $("kitlink").hidden = !REQUEST_FORM;
function route() { let v = location.hash.slice(1); if (!VIEWS.includes(v)) v = "cases"; for (const x of VIEWS) $("v-" + x).hidden = x !== v; for (const a of $("nav").children) a.toggleAttribute("aria-current", a.getAttribute("href") === "#" + v); $("nav").hidden = false; if (v === "review") drawReview(); }
const fill = () => $("sel").innerHTML = LIST().map(c => `<option value="${c.id}">${c.id}. ${esc(c.theme)}</option>`).join(""); fill();
$("set").onchange = e => { set = e.target.value; by = set === "20" ? "rules" : "model"; fill(); cur = LIST()[0].id; drawCase(); };
$("by").onclick = e => { const k = e.target.dataset.by; if (k) { by = k; drawCase(); } };
$("sel").onchange = e => { cur = +e.target.value; drawCase(); }; $("prev").onclick = () => { cur--; drawCase(); }; $("next").onclick = () => { cur++; drawCase(); };
$("case").addEventListener("click", e => { const l = e.target.dataset && e.target.dataset.look; if (l) { look = l; drawCase(); } });
$("v-compare").addEventListener("click", e => { const g = e.target.dataset && e.target.dataset.go; if (g) { set = "20"; by = "rules"; fill(); cur = +g; drawCase(); } });
const hot = window.claude && window.claude.hot; if (hot && hot.snapshot) hot.snapshot(() => ({ cur, look, set, by, S }));
const boot = d => { if (d && d.cur) { cur = d.cur; look = d.look; set = d.set || "20"; by = d.by || "rules"; S = d.S; fill(); } drawCase(); drawCompare(); drawRules(); drawKit($("v-kit")); route(); };
addEventListener("hashchange", () => { route(); scrollTo(0, 0); });
if (hot && hot.ready) hot.ready(boot); else boot(hot && hot.data);
}
