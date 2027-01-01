/* Runs make_forms.gs against stand-ins for Google's services. Run with: node test.js */
const a = require("assert"), fs = require("fs"), vm = require("vm"), path = require("path");
const items = [], logs = [], sent = [], triggers = []; const made = [];
const chain = o => new Proxy(o, { get: (t, k) => k in t ? t[k] : v => { if (/^set/.test(k)) t["_" + k.slice(3)] = v; return chain(t); } });
const item = type => { const i = { type, createChoice: x => x, createResponse: x => x }; items.push(i); return chain(i); };
const form = chain({ addTextItem: () => item("text"), addParagraphTextItem: () => item("long"), addCheckboxItem: () => item("check"), getPublishedUrl: () => "PUBLIC", getEditUrl: () => "EDIT", createResponse: () => { const got = [], r = { withItemResponse: x => (got.push(x), r), toPrefilledUrl: () => "FILLED " + got.join(" ") }; return r; } }), store = {};
const ctx = vm.createContext({ PropertiesService: { getScriptProperties: () => ({ getProperty: k => store[k] || null, setProperty: (k, v) => { store[k] = v; } }) }, Logger: { log: x => logs.push(x) }, Session: { getEffectiveUser: () => ({ getEmail: () => "owner@example.org" }) }, MailApp: { sendEmail: m => sent.push(m) },
  FormApp: { create: (...x) => { made.push(x); return form; }, createTextValidation: () => chain({ requireTextIsEmail: () => chain({ build: () => "EMAIL" }) }) },
  ScriptApp: { getProjectTriggers: () => triggers, newTrigger: f => ({ forForm: () => ({ onFormSubmit: () => ({ create: () => triggers.push(f) }) }) }) } });
vm.runInContext(fs.readFileSync(path.join(__dirname, "make_forms.gs"), "utf8"), ctx);
ctx.makeForms(); a.deepEqual(made.map(x => x[1]), [true, true]); a.deepEqual(triggers, ["sendAlert"]); a.equal(items.length, 11); a.equal(items[1]._Validation, "EMAIL"); a.deepEqual(items.map(i => i._Required), [true, true, true, true, false, true, true, true, true, true, true]); a.match(logs.join(), /REQUEST_FORM: PUBLIC.*STATEMENT_FORM: FILLED __TEXT__ __IDEA__ __PROBLEMS__ __ENGLISH__/);
ctx.makeForms(); a.equal(made.length, 2); /* again: nothing new */ delete store.statement; ctx.makeForms(); a.equal(made.length, 3); a.deepEqual(triggers, ["sendAlert"]); /* after the first version of this script: only the statement form */
const send = v => { ctx.sendAlert({ response: { getTimestamp: () => "T", getItemResponses: () => Object.entries(v).map(([k, x]) => ({ getItem: () => ({ getTitle: () => k }), getResponse: () => x })) } }); return sent.pop(); };
const full = { "Your name": "Ana\nBcc: x@y.z", Email: "ana@uni.edu", Organization: "Uni", "Your role": "Researcher", "What do you plan to do with the data?": "Compare\nmy tool", "Please confirm": ["I won't"] };
let m = send(full); a.equal(m.to, "owner@example.org"); a.equal(m.replyTo, "ana@uni.edu"); a.equal(m.subject, "Research data request from Ana Bcc: x@y.z (Uni)"); for (const x of ["ana@uni.edu", "Compare\nmy tool", "Country: Not given"]) a(m.body.includes(x), x);
a.equal(send({ ...full, Email: "a@b.co, c@d.co" }).replyTo, undefined); console.log("form script tests passed");
