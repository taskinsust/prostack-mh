const fs=require("fs"),raw=fs.readFileSync("model_raw.txt","utf8").trim(),h=require("crypto").createHash("sha256").update(raw).digest("hex");
if(h!=="c2d09623f386777b34b19a66bea785b3bf7cb6d42c064a18756c87b3db786f80")throw Error("checksum "+h);
const st=require("../site/cases.js"),cs=st.CASES||st,cases={};
for(const l of raw.split("\n")){const [id,s,r,d,m,w]=l.split("|"),t=cs.find(c=>c.id==id).statement;
 cases[id]={stack:+s,roberta:+r,distil:+d,masked:+m,words:w.split(",").map(x=>{const[a,v]=x.split(":");return[+a,t.slice(+a).match(/^\w+/)[0],v/1000]})};}
const limit={limit:.89,validation_accuracy_accepted:.9501187648456056,validation_accepted:421,validation_posts:496,accuracy_without_gate:.9173387096774194};
fs.writeFileSync("../site/model.js","const MODEL = "+JSON.stringify({limit,cases})+";\nif (typeof module !== 'undefined') module.exports = { MODEL };\n");
const {check,gate}=require("../site/engine.js");let n=0;
for(const c of cs){const k=check(c),g=gate(cases[c.id],k,.89);n+=g.declined;console.log(c.id,k.result,c.expected,g.declined?"DECLINED "+g.reasons.map(x=>x[0]):g.label+" "+g.confidence)}
console.log("declined",n);
