/* Run with: node test.js */
const a = require("assert"), { load, PROBLEMS, IDEAS } = require("./score.js"), q = s => '"' + s.replace(/"/g, '""') + '"';
const H = "Timestamp,Statement,Idea,Problems mentioned,First language English,Keep\n", hard = "I tell them it's fine, \"honestly\", but I don't sleep and I can't be bothered with my friends any more.", well = "I'm only here about my knee, really. I sleep well and I'm enjoying the garden now that it's warm.";
const row = (s, i, p, k = "yes") => ["1/1/2027", q(s), i, p, "first", k].join(",") + "\n", why = (...r) => load(H + row(...r)).refused[0]?.[1];
let r = load(H + row(hard, "H1", "phq3 phq1") + row(well, "W5", "none") + row(well + " ", "W5", "none") + row(hard, "H1", "phq3 phq1", "") + row(hard, "H1", "phq3 phq1", "no"));
a.deepEqual(r.cases.map(c => [c.expected, c.follow]), [["words_more", "yes"], ["match", "no"]]); a.equal(r.unread, 1); a.deepEqual(r.refused.map(x => x[0]), [4, 6]); a.equal(r.cases[0].statement, hard);
a.match(why(hard, "H1", "phq3"), /at least two/); a.match(why(well, "W1", "phq3"), /none of the problems/); a.match(why(hard, "X9", "none"), /idea/); a.match(why(hard, "H1", "phq3 phq9"), /isn't on the list/);
a.match(why(hard + " I want to die.", "H1", "phq3 phq1"), /self-harm/); a.match(why(hard + " Mail me at bob@x.com", "H1", "phq3 phq1"), /email/); a.match(why("I feel sad", "H1", "phq3 phq1"), /15 words/);
a.equal(load(H.replace(/\n/, "\r\n") + row(hard, "H1", "phq3 phq1").replace(/\n/, "\r\n")).cases.length, 1); a.throws(() => load("Statement\nx\n"), /Idea/);
a.equal(PROBLEMS.length, 15); a.equal(IDEAS.filter(x => x[1] === "hard").length, 5); console.log("collection tests passed");
