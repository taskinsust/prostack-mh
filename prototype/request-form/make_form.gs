/* Creates the "Request the research data" Google Form and emails you each time someone sends it.
   1. Sign in to the Google account that should receive the emails, open https://script.google.com and choose New project.
   2. Paste this whole file in place of what is there, save, choose makeForm next to Run, and press Run.
   3. Allow access. Google may warn that the app isn't verified, because it is your own script: choose Advanced, then Go to the project.
   4. Copy the form link from the Execution log into site/forms.js.
   Keep the project: deleting it stops the emails. The emails go to the account that runs this, so no address is written here. */
const Q = { name: "Your name", email: "Email", org: "Organization", role: "Your role", country: "Country", use: "What do you plan to do with the data?" };

function makeForm() {
  if (ScriptApp.getProjectTriggers().length) throw new Error("The form already exists. Open it from Google Drive.");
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
  Logger.log("Form link for the website: " + form.getPublishedUrl());
  Logger.log("Read or edit the form: " + form.getEditUrl());
  Logger.log("Emails will go to: " + Session.getEffectiveUser().getEmail());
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
