/* Write a case: people invent a statement from an idea. It is checked here, then sent through a Google Form.
   Nothing is saved on this site. The idea decides the expected answer, so nobody needs to know how the check works. */
const IDEAS = [
  ["H1", "hard", "Someone who tells everybody they're fine, but is having a hard time."],
  ["H2", "hard", "Someone who thinks everyone feels the way they do, so it isn't worth mentioning."],
  ["H3", "hard", "Someone who is embarrassed about how they've been, and plays it down."],
  ["H4", "hard", "Someone who mostly talks about their job or family, but lets slip that they're struggling."],
  ["H5", "hard", "Someone who doesn't have much time for doctors or questionnaires, and isn't doing well."],
  ["W1", "well", "Someone who is doing well and only filled in the form because they were asked to."],
  ["W2", "well", "Someone who is fine, but is worried enough about a relative or friend to ask for advice."],
  ["W3", "well", "Someone who had a bad time years ago and is well now."],
  ["W4", "well", "Someone who is busy and a bit tired, in a good way."],
  ["W5", "well", "Someone who came about something else entirely, such as a sore knee."]
];
/* The self-harm question is left out on purpose: nobody is asked to write about it. */
const PROBLEMS = RULES.topics.filter(([s, i]) => s + i !== "phq9").map(([s, i, l]) => [s + i, l]);
const ENGLISH = { first: "Yes", other: "No", "": "Rather not say" };

/* What still has to be fixed before a statement can be used, or "". Also used on the answers that come back. */
function writeProblem(text, idea, picked) {
  const kind = (IDEAS.find(x => x[0] === idea) || [])[1];
  if (!kind) return "The idea isn't on the list."; if (hasHelp(text)) return "We can't accept statements that mention suicide or self-harm."; const p = problem(text); if (p) return p;
  if (text.length > 1200) return "Keep it under 1,200 characters."; if (picked.some(k => !PROBLEMS.some(x => x[0] === k))) return "A problem isn't on the list.";
  if (kind === "hard" && picked.length < 2) return "Tick at least two problems that your person mentions having now. If there's only one, add another to the statement."; if (kind === "well" && picked.length) return "This person should have none of the problems now."; return "";
}
const sendLink = (form, v) => Object.entries(v).reduce((u, [k, x]) => u.replace("__" + k + "__", () => encodeURIComponent(x)), form);

function drawWrite(box, esc) {
  let order = [], idea = null; const q = s => box.querySelector(s);
  /* Ideas come in random order, taking turns between people who struggle and people who are well. */
  const next = () => { if (!order.length) { const mix = k => IDEAS.filter(x => x[1] === k).map(x => [Math.random(), x]).sort((a, b) => a[0] - b[0]).map(x => x[1]), a = mix("hard"), b = mix("well"), flip = Math.random() < .5; order = a.flatMap((x, i) => flip ? [b[i], x] : [x, b[i]]); } return order.pop(); };
  box.innerHTML = `<h1>Write a few sentences as an invented patient</h1>
    <p style="max-width:70ch;margin-top:12px">The prototype struggles with everyday language: it caught only ${TESTS.typed30.model.caught} of ${TESTS.typed30.model.need} such cases. Those were invented for this project and came from one source, so statements written by other people make a fairer test.</p>
    <p style="max-width:70ch;margin-top:10px"><strong>Please don't write about yourself or anyone you know.</strong> If you're having a hard time, this page can't help, but people can. In the US, call or text 988 at any hour. Elsewhere, call your local emergency number.</p>
    ${STATEMENT_FORM ? "" : `<p class="help"><strong>This page isn't open yet.</strong> You can try it, but nothing can be sent.</p>`}
    <div class="idea"><span class="small soft">Your person</span><p id="wIdea"></p><button type="button" id="wNext" style="margin-top:12px">Give me another idea</button></div>
    <div class="rev"><div style="margin-top:22px"><label for="wText"><strong>What would they say about the last two weeks?</strong></label><ul class="small soft" style="margin:6px 0 10px;padding-inline-start:20px"><li>15 to 150 words, in English, the way people really talk or type. Spelling mistakes are fine.</li><li>Write it yourself, without an AI tool, and before trying it on \u201cTry your own\u201d.</li><li>No names, emails or phone numbers, and please leave out suicide and self-harm.</li></ul><textarea id="wText" rows="7" autocomplete="off"></textarea><div class="cnt"><span id="wCnt"></span></div><div id="wHelp" aria-live="polite"></div></div>
    <fieldset id="wPick"><legend>Which of these does your person say they have now?</legend><p class="small soft">Tick at least two, and only those the statement mentions.</p><div class="ticks">${PROBLEMS.map(([k, l]) => `<label class="agree"><input type="checkbox" name="wp" value="${k}"><span>${esc(l)}</span></label>`).join("")}</div></fieldset>
    <fieldset><legend>Is English your first language? (optional)</legend><div class="opts">${Object.entries(ENGLISH).map(([k, l]) => `<label><input type="radio" name="wEng" value="${k}" ${k ? "" : "checked"}>${l}</label>`).join("")}</div></fieldset>
    <label class="agree"><input type="checkbox" id="wOwn"><span>I'm 18 or older, I made this up, and I wrote it myself. It isn't about a real person.</span></label>
    <label class="agree"><input type="checkbox" id="wOk"><span>It may be used to test this and other software, and published without my name. Once published, it can't be taken back.</span></label>
    <div class="acts"><button class="main" type="button" id="wGo">Check my statement</button><button type="button" id="wClr">Clear</button></div><div id="wOut" role="status" style="margin-top:14px"></div></div>`;
  const show = () => { q("#wIdea").textContent = idea[2]; q("#wPick").hidden = idea[1] !== "hard"; }, stale = () => { q("#wOut").innerHTML = ""; };
  const count = () => { const t = q("#wText").value, n = wordsOf(t).length, h = hasHelp(t); q("#wCnt").innerHTML = `<b class="${n > 150 ? "no" : ""}">${n}</b> of 15 to 150 words`; if (h !== !!q("#wHelp").firstChild) q("#wHelp").innerHTML = h ? `<div class="help"><strong>If any of this is about you, please talk to someone now.</strong> In the US, call or text 988 at any hour, or call 911 if you're in danger. Elsewhere, call your local emergency number. Nothing you typed has been sent, and nobody here can see it.<p style="margin-top:8px">If it's made up, please leave this part out. We don't collect statements about suicide or self-harm.</p></div>` : ""; };
  const clear = () => { q("#wText").value = ""; for (const x of box.querySelectorAll("input[type=checkbox]")) x.checked = false; q("[name=wEng][value='']").checked = true; stale(); count(); };
  idea = next(); show(); count();
  box.addEventListener("input", () => { stale(); count(); });
  q("#wNext").onclick = () => { idea = next(); for (const x of box.querySelectorAll("[name=wp]")) x.checked = false; show(); stale(); };
  q("#wClr").onclick = clear;
  q("#wGo").onclick = () => { const text = q("#wText").value.trim().replace(/\s+/g, " "), picked = idea[1] === "hard" ? [...box.querySelectorAll("[name=wp]:checked")].map(x => x.value) : [], p = writeProblem(text, idea[0], picked) || (q("#wOwn").checked && q("#wOk").checked ? "" : "Tick both boxes at the end if you agree."), out = q("#wOut");
    if (p) { out.innerHTML = `<p style="color:var(--red);font-weight:600">${esc(p)}</p>`; return; }
    if (!STATEMENT_FORM) { out.innerHTML = "<p><strong>Your statement is ready, but this page isn't open yet.</strong> Nothing was sent.</p>"; return; }
    const link = sendLink(STATEMENT_FORM, { TEXT: text, IDEA: idea[0], PROBLEMS: picked.join(" ") || "none", ENGLISH: q("[name=wEng]:checked").value || "not said" });
    out.innerHTML = `<div class="idea" style="margin-top:0"><strong>Ready. One step left.</strong><p style="font-size:17px">This opens a Google Form with your statement filled in. Press Submit there to send it. We don't ask for your name or email.</p><div class="acts" style="margin-top:12px"><a class="btn main" target="_blank" rel="noopener" href="${esc(link)}">Open the form</a><button type="button" id="wAgain">Write another</button></div></div>`;
    q("#wAgain").onclick = () => { idea = next(); clear(); show(); q("#wText").focus(); scrollTo(0, 0); }; };
}
