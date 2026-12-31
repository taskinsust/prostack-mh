/* Scores held-out cases once with the final model, next to the original rules and the scores alone. */
const fs=require("fs"),{makeEncoder}=require("../site/encoder.js"),{LEARNED}=require("../site/mismatch.js"),{CASES}=require("../site/cases.js"),M=JSON.parse(fs.readFileSync("../site/learned.json"));
const b=fs.readFileSync("../site/minilm.bin"),E=makeEncoder(JSON.parse(fs.readFileSync("../site/minilm.json")),b.buffer.slice(b.byteOffset,b.byteOffset+b.length)),cache=new Map();
const A=JSON.parse(fs.readFileSync("cases500.json"));
function report(name,cs){const sys={"scores alone":(c,k)=>[null,k.scoreOnly],"rules 0.1":(c,k)=>[k.result,k.software],"model":(c)=>{const r=LEARNED.run(c,E,M,cache);return[r.result,r.software,r]}},out={cases:cs.length};
 for(const[n,f]of Object.entries(sys)){const o={need:0,caught:0,fine:0,false_alarms:0,right:0,wrong:0,not_sure:0,hidden:0,hidden_caught:0,kinds:{}};
  for(const c of cs){const[r,fl]=f(c,check(c)),k=o.kinds[c.kind||c.theme]??=[0,0];k[1]++;if(r===c.expected)k[0]++;
   if(c.follow==="yes"){o.need++;o.caught+=fl;const p=check(c);if(!p.scoreOnly){o.hidden++;o.hidden_caught+=fl}}else if(c.follow==="no"){o.fine++;o.false_alarms+=fl}
   if(r!==null){if(r===c.expected)o.right++;else if(r==="not_sure")o.not_sure++;else o.wrong++}}
  out[n]=o}
 console.log("\n"+name);for(const n in sys)console.log(n,JSON.stringify(out[n]));return out}
if(process.argv[2]==="parity"){const t=A.filter(c=>c.part==="train");let ok=0;for(const c of t)ok+=LEARNED.run(c,E,M,cache).guess===c.expected;console.log("training fit",ok,"of",t.length)}
else fs.writeFileSync("test_results_"+M.version+".json",JSON.stringify({test100:report("100 test cases, unseen wording",A.filter(c=>c.part==="test")),first20:report("First 20 cases",CASES),typed30:report("30 typed statements",require("./typed.js").TYPED)},null,1));
