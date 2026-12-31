const {LEARNED}=require("../site/mismatch.js");console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0)).map(LEARNED.cues)));
