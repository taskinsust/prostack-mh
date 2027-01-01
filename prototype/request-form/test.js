/* Runs make_form.gs against stand-ins for Google's services. Run with: node test.js */
const a = require("assert"), fs = require("fs"), vm = require("vm"), path = require("path");
const items = [], logs = [], sent = [], triggers = []; let made = [];
const chain = o => new Proxy(o, { get: (t, k) => k in t ? t[k] : v => { if (/^set/.test(k)) t["_" + k.slice(3)] = v; return chain(t); } });
const item = type => { const i = { type, createChoice: x => x }; items.push(i); return chain(i); };
const form = chain({ addTextItem: () => item("text"), addParagraphTextItem: () => item("long"), addCheckboxItem: () => item("check"), getPublishedUrl: () => "PUBLIC", getEditUrl: () => "EDIT" });
const ctx = vm.createContext({ Logger: { log: x => logs.push(x) }, Session: { getEffectiveUser: () => ({ getEmail: () => "owner@example.org" }) }, MailApp: { sendEmail: m => sent.push(m) },
  FormApp: { create: (...x) => { made = x; return form; }, createTextValidation: () => chain({ requireTextIsEmail: () => chain({ build: () => "EMAIL" }) }) },
  ScriptApp: { getProjectTriggers: () => triggers, newTrigger: f => ({ forForm: () => ({ onFormSubmit: () => ({ create: () => triggers.push(f) }) }) }) } });
vm.runInContext(fs.readFileSync(path.join(__dirname, "make_form.gs"), "utf8"), ctx);
ctx.makeForm(); a.equal(made[1], true); a.deepEqual(triggers, ["sendAlert"]); a.equal(items.length, 7); a.equal(items[1]._Validation, "EMAIL"); a.deepEqual(items.map(i => i._Required), [true, true, true, true, false, true, true]); a.match(logs.join(), /PUBLIC/);
a.throws(() => ctx.makeForm(), /already exists/);
const send = v => { ctx.sendAlert({ response: { getTimestamp: () => "T", getItemResponses: () => Object.entries(v).map(([k, x]) => ({ getItem: () => ({ getTitle: () => k }), getResponse: () => x })) } }); return sent.pop(); };
const full = { "Your name": "Ana\nBcc: x@y.z", Email: "ana@uni.edu", Organization: "Uni", "Your role": "Researcher", "What do you plan to do with the data?": "Compare\nmy tool", "Please confirm": ["I won't"] };
let m = send(full); a.equal(m.to, "owner@example.org"); a.equal(m.replyTo, "ana@uni.edu"); a.equal(m.subject, "Research data request from Ana Bcc: x@y.z (Uni)"); for (const x of ["ana@uni.edu", "Compare\nmy tool", "Country: Not given"]) a(m.body.includes(x), x);
a.equal(send({ ...full, Email: "a@b.co, c@d.co" }).replyTo, undefined); console.log("request form tests passed");
