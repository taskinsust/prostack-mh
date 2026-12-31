const {check}=require("../site/engine.js"),{CASES}=require("../site/cases.js");let L=0;
const c={score:{caught:0,missed:0,false_alarm:0,clear:0},soft:{caught:0,missed:0,false_alarm:0,clear:0}};
for(const k of CASES){const r=check(k);if(k.follow!=="unclear")for(const [n,f] of [["score",r.scoreOnly],["soft",r.software]])c[n][k.follow==="yes"?(f?"caught":"missed"):(f?"false_alarm":"clear")]++;
 if(r.result===k.expected)L++;console.log(String(k.id).padStart(2),`PHQ ${r.phq} GAD ${r.gad}`.padEnd(14),("exp "+k.expected).padEnd(16),("got "+r.result).padEnd(16),r.result===k.expected?"ok ":"XX ",("follow "+k.follow).padEnd(15),"score",r.scoreOnly?"Y":"-","soft",r.software?"Y":"-",r.safety?"SAFETY":"","|",r.topics.map(t=>t.scale+t.item+"="+t.score+":"+t.phrases.map(p=>p.text)).join("; "))}
console.log("label agreement",L,"/",CASES.length,JSON.stringify(c));
