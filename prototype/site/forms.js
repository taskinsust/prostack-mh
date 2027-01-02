/* Links to the two Google Forms, as printed by google-forms/make_forms.gs. While a link is empty, its page says it isn't open and its menu entry is hidden. */
const REQUEST_FORM = "";
const STATEMENT_FORM = "";

/* The packaged test kit is not on this site. People ask for it, and it is sent to them once the request has been read. */
function drawKit(box) {
  const names = { "scores alone": "Scores alone", "rules 0.1": "Phrase checklist 0.1", model: "Trained model 0.3" }, sets = [["First 20 cases", TESTS.first20], ["100 test cases", TESTS.test100], ["30 typed statements", TESTS.typed30]];
  box.innerHTML = `<h1>Test your own tool on the same 150 invented cases</h1>
    <p style="max-width:70ch;margin-top:12px">If you're building or studying software that reads questionnaire answers and patients' words, you can run it on these cases and compare it with this prototype. You don't need to use any of our code.</p>
    <div class="acts">${REQUEST_FORM ? `<a class="btn main" href="${REQUEST_FORM}" target="_blank" rel="noopener">Request the data</a>` : `<button class="main" disabled>Request the data</button>`}</div>
    <p class="small soft" style="max-width:70ch;margin-top:10px">${REQUEST_FORM ? "This opens a Google Form that asks for your name, email, organization and what you plan to do. Taskin Khaleque reads each request and replies by email. Your details are used only for this." : "Requests aren't open yet."}</p>
    <div class="cols"><div><h3>What's in it</h3><ul><li>150 cases, each with PHQ-9 and GAD-7 answers and a short statement</li><li>The draft expected answers, in a separate file</li><li>A small scoring program that needs only Python</li></ul></div>
    <div><h3>What a score means</h3><ul><li>It shows how a tool behaves on invented text, not that it's safe or works on real patients.</li><li>Every case is invented, and the expected answers are drafts from one source. No clinician has confirmed them.</li></ul></div>
    <div><h3>What we ask</h3><ul><li>Don't train or adjust your tool on these cases, and don't use the kit to approve a tool for patient care.</li><li>Send others to this page instead of passing the data on.</li><li>Tell us how your tool did, even if the result is poor.</li></ul></div></div>
    <h2 style="margin-top:36px">Results to compare with</h2><table class="stack"><thead><tr><th>Cases</th><th>Method</th><th>Caught</th><th>False alarms</th></tr></thead><tbody>${sets.map(([n, z]) => Object.keys(names).map((k, i) => `<tr><td data-l="Cases">${i ? "" : `<strong>${n}</strong>`}</td><td data-l="Method">${names[k]}</td><td data-l="Caught">${z[k].caught} of ${z[k].need}</td><td data-l="False alarms">${z[k].false_alarms} of ${z[k].fine}</td></tr>`).join("")).join("")}</tbody></table>`;
}
