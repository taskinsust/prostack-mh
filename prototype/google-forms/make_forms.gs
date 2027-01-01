/* Creates the website's two Google Forms: "Request the research data", which emails you each request, and "Made-up statement".
   1. Sign in to the Google account that should receive the emails, open https://script.google.com and choose New project.
   2. Paste this whole file in place of what is there, save, choose makeForms next to Run, and press Run.
   3. Allow access. Google may warn that the app isn't verified, because it is your own script: choose Advanced, then Go to the project.
   4. Copy the two website lines from the Execution log into site/forms.js.
   Keep the project: deleting it stops the emails. The emails go to the account that runs this, so no address is written here.
   Running it again, or in a project that already made the request form, adds only what is missing. */
const Q = { name: "Your name", email: "Email", org: "Organization", role: "Your role", country: "Country", use: "What do you plan to do with the data?" };

function makeForms() {
  const done = PropertiesService.getScriptProperties();
  if (ScriptApp.getProjectTriggers().length) Logger.log("The request form already exists, so it was left as it is.");
  else makeRequestForm();
  if (!done.getProperty("statement")) done.setProperty("statement", makeStatementForm());
  Logger.log("STATEMENT_FORM: " + done.getProperty("statement"));
}

function makeRequestForm() {
  const form = FormApp.create("Request the research data: words and scores test kit", true);
  form.setDescription("Ask for the 150 invented cases, the draft answers and the scoring program. Taskin Khaleque reads each request and replies by email. Your details are used only for this, and you can ask for them to be deleted.\n\nPlease don't include anything about a real patient.");
  const line = (title, help, required) => form.addTextItem().setTitle(title).setHelpText(help).setRequired(required);
  line(Q.name, "", true);
  line(Q.email, "The data is sent to this address, so please check it.", true).setValidation(FormApp.createTextValidation().setHelpText("Enter a full email address, such as name@example.org.").requireTextIsEmail().build());
  line(Q.org, "Or write Independent.", true);
  line(Q.role, "For example: researcher, developer, clinician, student.", true);
  line(Q.country, "", false);
  form.addParagraphTextItem().setTitle(Q.use).setRequired(true);
  const terms = form.addCheckboxItem().setTitle("Please confirm").setRequired(true);
  terms.setChoices([terms.createChoice("I won't use the data to approve a tool for patient care or to train a tool, and I'll send others to the request page instead of passing it on.")]);
  form.setConfirmationMessage("Thank you. Your request will be read, and you'll get a reply by email.");
  ScriptApp.newTrigger("sendAlert").forForm(form).onFormSubmit().create();
  Logger.log("REQUEST_FORM: " + form.getPublishedUrl());
  Logger.log("Read or edit the requests: " + form.getEditUrl());
  Logger.log("Emails will go to: " + Session.getEffectiveUser().getEmail());
}

/* Returns a link that opens the form with the website's answers filled in. The website replaces the __WORDS__. */
function makeStatementForm() {
  const form = FormApp.create("Words and scores: made-up statement", true), own = "Filled in by the website. Please leave it as it is.";
  form.setDescription("Your statement should already be filled in. Check it and press Submit. If the boxes are empty, start from the website instead: https://taskinsust.github.io/prostack-mh/#write\n\nDon't write about yourself or a real person. If you're having a hard time, call or text 988 in the US, or your local emergency number. Nobody watches these answers live.");
  const items = [form.addParagraphTextItem().setTitle("Statement").setRequired(true)];
  ["Idea", "Problems mentioned", "First language English"].forEach(t => items.push(form.addTextItem().setTitle(t).setHelpText(own).setRequired(true)));
  form.setConfirmationMessage("Thank you. Your statement was sent.");
  const filled = form.createResponse();
  ["__TEXT__", "__IDEA__", "__PROBLEMS__", "__ENGLISH__"].forEach((v, i) => filled.withItemResponse(items[i].createResponse(v)));
  Logger.log("Read or edit the statements: " + form.getEditUrl());
  return filled.toPrefilledUrl();
}

/* Runs by itself after each request. Reply to the email to answer the person. */
function sendAlert(e) {
  const answers = {};
  e.response.getItemResponses().forEach(r => { answers[r.getItem().getTitle()] = [].concat(r.getResponse()).join(", "); });
  const get = k => String(answers[Q[k]] || "").trim(), short = k => get(k).replace(/\s+/g, " ").slice(0, 60);
  const mail = { to: Session.getEffectiveUser().getEmail(), name: "Research data requests",
    subject: "Research data request from " + short("name") + " (" + short("org") + ")",
    body: "Someone is interested in your research and asked for the data.\n\n" +
      Object.keys(Q).map(k => Q[k] + ": " + (get(k) || "Not given")).join("\n\n") +
      "\n\nSent: " + e.response.getTimestamp() + "\n\nIf you approve, reply to this email and attach the data. The reply goes to the address above. Nobody has checked that the address belongs to this person." };
  if (/^[^\s@,;<>]+@[^\s@,;<>]+\.[^\s@,;<>]+$/.test(get("email"))) mail.replyTo = get("email");
  MailApp.sendEmail(mail);
}
