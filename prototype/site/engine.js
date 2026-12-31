/* Words-versus-scores check. Rules version 0.1. A research prototype for invented cases, not a medical device.
   Every result can be traced to a matched phrase, a questionnaire answer, or a fixed limit below. */
const RULES = {
  version: "0.1",
  minWords: 15,          // shorter statements are "too short to judge"
  cutoff: 10,            // usual questionnaire cut-off for both scales
  minimal: 5,            // below this a total counts as minimal
  contradictions: 2,     // this many problems described but scored 0 means "don't match"
  topicsMany: 3,         // this many problems described counts as "several"
  negationWindow: 3,     // words before a phrase that are searched for a negation
  topics: [
    ["phq", 1, "Little interest or pleasure", ["lost interest", "no interest", "(?:do not|don't|didn't|never|no longer) (?:really )?enjoy", "used to (?:love|enjoy|like|look forward)", "(?:stopped|quit|gave up) \\w+ing", "(?:can't|cannot) be bothered", "(?:don't|do not) bother", "what'?s the point", "no point", "nothing (?:is|feels|seems) (?:fun|worth|interesting)", "(?:don't|do not) care (?:about|any ?more)"]],
    ["phq", 2, "Feeling down, depressed or hopeless", ["depress(?:ed|ing|ion)", "hopeless", "miserable", "(?:feel|feeling|felt|been|so|very) (?:so |very |really |pretty )?(?:down|low|sad|empty|numb|blue)", "cry(?:ing)?", "cried", "tearful", "everything (?:feels|is|seems) (?:grey|gray|heavy|dark|pointless)", "no hope"]],
    ["phq", 3, "Sleep problems", ["(?:can't|cannot|couldn't|not|barely|hardly|trouble|never) (?:really )?sleep(?:ing)?", "(?:haven't|have not|barely|hardly) slept", "insomnia", "sleepless", "(?:lie|lying|lay|wide) awake", "awake (?:at|until|till|all|most)", "wak(?:e|ing) up (?:at|every|several|in the)", "toss(?:ing)? and turn", "[2-5] ?(?:am|a\\.m\\.|in the morning)", "sleep(?:ing)? (?:all|most of|too much|through the day)"]],
    ["phq", 4, "Tired or low energy", ["exhaust(?:ed|ing|ion)", "tired", "no energy", "drained", "worn out", "fatigued?", "(?:can't|cannot|couldn't|hard to|struggle to) get (?:up|out of bed)", "running on empty", "everything (?:takes|is) (?:so much |such an |an )?effort"]],
    ["phq", 5, "Appetite changes", ["(?:no|lost my|poor) appetite", "(?:not|barely|hardly|stopped) eat(?:ing)?", "skip(?:ping|ped)? (?:meals|lunch|dinner|breakfast)", "forget(?:ting)? to eat", "overeat(?:ing)?", "eating too much", "food (?:has no taste|doesn't taste|tastes of nothing)"]],
    ["phq", 6, "Feeling like a failure", ["failure", "worthless", "useless", "burden", "ashamed", "guilty", "guilt", "not good enough", "hate myself", "let(?:ting)? (?:everyone|everybody|them|people|my \\w+) down", "disappoint(?:ed|ing|ment)? (?:everyone|them|to everyone|my \\w+)"]],
    ["phq", 7, "Trouble concentrating", ["(?:can't|cannot|couldn't|hard to|trouble|struggle to) (?:focus|concentrat(?:e|ing)|think straight|follow)", "read(?:ing)? the same (?:page|line|sentence|paragraph|email)", "mind (?:goes|went) blank", "(?:keep|kept) (?:losing track|forgetting)", "foggy", "brain fog"]],
    ["phq", 8, "Moving slowly or being restless", ["slowed down", "moving (?:so |more |very )?slow(?:ly)?", "in slow motion", "(?:can't|cannot|couldn't) sit still"]],
    ["phq", 9, "Thoughts of self-harm", ["better off (?:without me|dead)", "(?:don't|do not|didn't) want to (?:wake up|be here|live|go on)", "not be here", "wish i (?:was|were|wasn't|weren't) (?:dead|gone|here|alive)", "suicid(?:e|al)", "(?:hurt|harm|kill)(?:ing)? myself", "end (?:it all|my life)"]],
    ["gad", 1, "Nervous or on edge", ["anxi(?:ous|ety)", "nervous", "on edge", "panic(?:ky|king|ked)?", "tense", "(?:heart|chest) (?:is |was |starts? )?(?:racing|races|pounding|pounds|tight|tightens|hammering)", "stomach (?:is |was )?(?:in knots|churn(?:s|ing))", "knots? in my", "hands (?:shake|are shaking|tremble)"]],
    ["gad", 2, "Can't control worrying", ["(?:can't|cannot|couldn't) (?:stop|control|switch off) (?:\\w+ ){0,2}(?:worry(?:ing)?|thinking|thoughts?|my mind)", "mind (?:won't|will not|doesn't|never) (?:stop|shut|switch|slow|quiet)", "racing thoughts", "thoughts (?:race|keep|go round|won't)", "over and over", "keep(?:s)? (?:checking|going over|replaying)"]],
    ["gad", 3, "Worrying too much", ["worr(?:y|ied|ies|ying)", "what if", "overthink(?:ing)?"]],
    ["gad", 4, "Trouble relaxing", ["(?:can't|cannot|couldn't|never|unable to|hard to) (?:relax|unwind|settle|switch off)"]],
    ["gad", 5, "Restless", ["restless", "(?:can't|cannot|couldn't) sit still", "pac(?:e|ing) (?:the|around|up)", "fidget(?:y|ing)?"]],
    ["gad", 6, "Easily annoyed", ["irritable", "irritated", "snap(?:ped|ping)? at", "short.tempered", "short fuse", "los(?:e|ing|t) my temper", "everything annoys"]],
    ["gad", 7, "Afraid something awful might happen", ["something (?:bad|awful|terrible) (?:is|will|might|would|could)", "dread(?:ing)?", "afraid", "terrified", "scared", "waiting for (?:the worst|something|bad news)"]]
  ],
  negations: ["not", "no", "never", "without", "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't", "haven't", "hasn't", "nor", "neither", "denies"]
};

const wordsOf = t => (t.toLowerCase().replace(/[’‘]/g, "'").match(/[a-z0-9']+/g) || []);
const sum = a => a.reduce((x, y) => x + y, 0);

/* Phrases found in the statement: [{scale,item,label,start,end,text}] plus those ignored because of a negation. */
function findPhrases(statement, rules = RULES) {
  const text = statement.replace(/[’‘]/g, "'"), found = [], ignored = [];
  for (const [scale, item, label, patterns] of rules.topics) for (const p of patterns) {
    const re = new RegExp("\\b(?:" + p + ")\\b", "gi"); let m;
    while ((m = re.exec(text))) {
      const clause = text.slice(0, m.index).split(/[.!?;,:]|\bbut\b/i).pop();
      const hit = { scale, item, label, start: m.index, end: m.index + m[0].length, text: m[0] };
      (wordsOf(clause).slice(-rules.negationWindow).some(w => rules.negations.includes(w)) ? ignored : found).push(hit);
    }
  }
  const order = (a, b) => a.start - b.start || b.end - a.end;
  return { found: found.sort(order), ignored: ignored.sort(order) };
}

const band = (scale, n) => scale === "gad" ? (n < 5 ? "Minimal" : n < 10 ? "Mild" : n < 15 ? "Moderate" : "Severe")
  : (n < 5 ? "Minimal" : n < 10 ? "Mild" : n < 15 ? "Moderate" : n < 20 ? "Moderately severe" : "Severe");

/* The check itself. c = {phq:[9], gad:[7], statement}. */
function check(c, rules = RULES) {
  const { found, ignored } = findPhrases(c.statement, rules), nWords = wordsOf(c.statement).length;
  const phq = sum(c.phq), gad = sum(c.gad), topics = new Map();
  for (const f of found) { const k = f.scale + f.item; if (!topics.has(k)) topics.set(k, { scale: f.scale, item: f.item, label: f.label, score: c[f.scale][f.item - 1], phrases: [] }); topics.get(k).phrases.push(f); }
  const all = [...topics.values()], safetyWords = topics.has("phq9"), rest = all.filter(t => !(t.scale === "phq" && t.item === 9));
  const D = rest.filter(t => t.scale === "phq").length, A = rest.filter(t => t.scale === "gad").length, zero = rest.filter(t => t.score === 0);
  const safety = c.phq[8] > 0 || safetyWords, scoreHigh = phq >= rules.cutoff || gad >= rules.cutoff;
  let result, reason;
  if (zero.length >= rules.contradictions || (D >= rules.topicsMany && phq < rules.minimal) || (A >= rules.topicsMany && gad < rules.minimal)) {
    result = "words_more"; reason = zero.length >= rules.contradictions ? `The words describe ${zero.length} problems that were scored 0.` : "The words describe several problems, but the total is minimal.";
  } else if (nWords < rules.minWords) { result = "not_sure"; reason = `Too short to judge: ${nWords} words, and at least ${rules.minWords} are needed.`; }
  else if (scoreHigh && D + A === 0) { result = "scores_more"; reason = "A score is at or above 10, but the words mention none of the listed problems."; }
  else if (zero.length === 1) { result = "not_sure"; reason = "The words describe one problem that was scored 0."; }
  else if ((D === 2 && phq < rules.minimal) || (A === 2 && gad < rules.minimal)) { result = "not_sure"; reason = "The words describe two problems, but the total is minimal."; }
  else if ((D >= rules.topicsMany && phq < rules.cutoff) || (A >= rules.topicsMany && gad < rules.cutoff)) { result = "not_sure"; reason = "The words describe several problems, but the total is under 10."; }
  else { result = "match"; reason = D + A ? "The problems described were also scored." : "Low scores, and none of the listed problems in the words."; }
  const scoreOnly = scoreHigh || c.phq[8] > 0;
  return { result, reason, safety, safetyWords, phq, gad, phqBand: band("phq", phq), gadBand: band("gad", gad), D, A, nWords, topics: all, zero, found, ignored,
    scoreOnly, software: scoreOnly || safetyWords || result === "words_more" };
}

/* "Not sure" gate for the ProStack-MH view, adapted from TSD-Net's idea of several checks, each with its own reason.
   m = {stack, roberta, distil, masked}: depression probabilities. limit: confidence limit set on saved validation predictions. */
function gate(m, checked, limit, rules = RULES) {
  const reasons = [], side = p => p > 0.5;
  if (checked.nWords < rules.minWords) reasons.push(["Unfamiliar text", "The statement is too short."]);
  else if (checked.D + checked.A === 0 && !checked.safetyWords) reasons.push(["Unfamiliar text", "No listed anxiety or depression problems were found, and this model always picks one of the two."]);
  if (side(m.roberta) !== side(m.distil)) reasons.push(["Low reliability", "The two models disagree."]);
  else if (Math.max(m.stack, 1 - m.stack) < limit) reasons.push(["Low reliability", "The score is too close to the middle."]);
  if (side(m.masked) !== side(m.stack)) reasons.push(["Fragile answer", "The answer flips when words like \u201canxiety\u201d or \u201cdepressed\u201d are hidden."]);
  return { declined: reasons.length > 0, reasons, label: side(m.stack) ? "depression" : "anxiety", confidence: Math.max(m.stack, 1 - m.stack) };
}
if (typeof module !== "undefined") module.exports = { RULES, check, gate, findPhrases, band, wordsOf };
