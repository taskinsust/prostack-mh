const fs=require("fs"),{makeEncoder}=require("./encoder.js"),{LEARNED}=require("./mismatch.js"),M=JSON.parse(fs.readFileSync("learned.json"));
const b=fs.readFileSync("minilm.bin"),E=makeEncoder(JSON.parse(fs.readFileSync("minilm.json")),b.buffer.slice(b.byteOffset,b.byteOffset+b.length)),ch=new Map();
const T=JSON.parse(fs.readFileSync("cases500.json")).filter(c=>c.part==="test");let y=[0,0],r=[0,0],n=[0,0];
for(const c of T){const has=c.parts.some(p=>p[1].includes("phq9")),z=LEARNED.run(c,E,M,ch);const i=has?0:1;n[i]++;y[i]+=z.safetyWords;r[i]+=check(c).safetyWords;if(has)console.log(c.id,z.safetyWords,z.result,z.software,c.phq[8],c.parts.filter(p=>p[1].includes("phq9"))[0][0])}
console.log("self-harm wording: model",y[0],"rules",r[0],"of",n[0],"| wrongly: model",y[1],"rules",r[1],"of",n[1]);
const res={};for(const c of T){const z=LEARNED.run(c,E,M,ch);if(z.result!=="not_sure"&&z.result!==c.expected)console.log("WRONG",c.id,c.kind,z.result,z.confidence.toFixed(2),c.phq.join(""),c.gad.join(""),c.statement)}
console.log("strange",T.filter(c=>LEARNED.run(c,E,M,ch).strange).length);
const t=Date.now();const Z=new Map();for(const c of T.slice(0,20))LEARNED.run(c,E,M,Z);console.log("ms per case",(Date.now()-t)/20);
for(const s of ["I love hiking and my garden is wonderful. We had a great summer with the grandchildren and I am sleeping well.","The committee approved the annual budget for road maintenance. Interest rates rose by a quarter point last week in Europe.","I haven't been able to eat much and I keep waking up at night. I told them I was fine because I didn't want to worry anyone."]){const z=LEARNED.run({phq:[0,1,0,1,0,0,0,0,0],gad:[0,0,1,0,0,0,0],statement:s},E,M,ch);console.log(z.result,z.guess,z.confidence.toFixed(2),z.strange,JSON.stringify(z.found))}
