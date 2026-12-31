const {LEARNED}=require("./mismatch.js");console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0)).map(LEARNED.cues)));
