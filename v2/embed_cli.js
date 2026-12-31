const fs=require("fs"),{makeEncoder}=require("./encoder.js"),b=fs.readFileSync(__dirname+"/minilm.bin");
const e=makeEncoder(JSON.parse(fs.readFileSync(__dirname+"/minilm.json")),b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
const L=JSON.parse(fs.readFileSync(0)),t=Date.now(),o=L.map(x=>({v:[...e.embed(x)],n:e.tokens(x)}));console.error("ms/sentence",(Date.now()-t)/L.length);console.log(JSON.stringify(o));
