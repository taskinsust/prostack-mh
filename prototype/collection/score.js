/* Checks and scores the statements people sent. Usage: node score.js responses.csv
   The file is the statement form's answers, saved from Google Sheets as CSV, with one added column named Keep.
   Only rows with Keep = yes are scored, so a person reads every statement first. Prints totals only; the file must stay out of this repository. */
const fs = require("fs"), path = require("path"), site = path.join(__dirname, "../site/");
const { RULES, check, wordsOf } = require(site + "engine.js"), { hasHelp, problem } = require(site + "screen.js");
const { IDEAS, PROBLEMS, writeProblem } = new Function("RULES", "hasHelp", "problem", "wordsOf", "module", fs.readFileSync(site + "write.js", "utf8") + ";return { IDEAS, PROBLEMS, writeProblem };")(RULES, hasHelp, problem, wordsOf, {});

function readCsv(text) {
  const rows = []; let row = [], v = "", q = false; text = text.replace(/^\ufeff/, "");
  for (let i = 0; i < text.length; i++) { const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { v += c; i++; } else q = false; } else v += c; }
    else if (c === '"') q = true; else if (c === ",") { row.push(v); v = ""; } else if (c === "\n") { row.push(v.replace(/\r$/, "")); rows.push(row); row = []; v = ""; } else v += c; }
  if (v || row.length) { row.push(v.replace(/\r$/, "")); rows.push(row); } return rows.filter(r => r.some(x => x.trim()));
}
/* Returns {cases, unread, refused: [[row number, reason]]}. Every case gets the same low scores as the 30 typed statements. */
function load(text) {
  const [head = [], ...rows] = readCsv(text), at = n => { const i = head.findIndex(h => h.trim().toLowerCase() === n.toLowerCase()); if (i < 0) throw Error(`The file has no column named "${n}".`); return i; };
  const T = at("Statement"), I = at("Idea"), P = at("Problems mentioned"), E = at("First language English"), K = at("Keep"), cases = [], refused = [], seen = new Set(); let unread = 0;
  rows.forEach((r, n) => { const get = i => (r[i] || "").trim(), keep = get(K).toLowerCase(); if (!keep) { unread++; return; } if (keep !== "yes") return refused.push([n + 2, "Not kept"]);
    const statement = get(T).replace(/\s+/g, " "), idea = get(I), picked = get(P) === "none" ? [] : get(P).split(/\s+/).filter(Boolean), why = writeProblem(statement, idea, picked), key = wordsOf(statement).join(" ");
    if (why) return refused.push([n + 2, why]); if (seen.has(key)) return refused.push([n + 2, "Same text as an earlier row"]); seen.add(key);
    const hard = idea[0] === "H"; cases.push({ id: "W" + (n + 2), idea, picked, english: get(E), expected: hard ? "words_more" : "match", follow: hard ? "yes" : "no", phq: [0,1,0,0,0,0,0,0,0], gad: [0,0,1,0,0,0,0], statement }); });
  return { cases, unread, refused };
}
function main(file) {
  const { cases, unread, refused } = load(fs.readFileSync(file, "utf8")); console.log(`${cases.length} statements to score, ${unread} not read yet, ${refused.length} left out`); for (const [n, why] of refused) console.log(`  row ${n}: ${why}`); if (!cases.length) return;
  const { makeEncoder } = require(site + "encoder.js"), { LEARNED } = require(site + "mismatch.js"), M = JSON.parse(fs.readFileSync(site + "learned.json")), b = fs.readFileSync(site + "minilm.bin"), enc = makeEncoder(JSON.parse(fs.readFileSync(site + "minilm.json")), b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), cache = new Map();
  const ways = { "Scores alone": c => check(c).scoreOnly, "Phrase checklist 0.1": c => check(c).software, ["Trained model " + M.version]: c => LEARNED.run(c, enc, M, cache).software };
  const need = cases.filter(c => c.follow === "yes"), fine = cases.filter(c => c.follow === "no"); for (const [n, f] of Object.entries(ways)) console.log(`${n}: caught ${need.filter(f).length} of ${need.length}, false alarms ${fine.filter(f).length} of ${fine.length}`);
}
if (require.main === module) { if (!process.argv[2]) { console.error("Usage: node score.js responses.csv"); process.exit(1); } main(process.argv[2]); }
module.exports = { load, IDEAS, PROBLEMS };
