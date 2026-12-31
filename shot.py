import asyncio,sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"])
        for (w,h,th) in ((1280,900,"light"),(400,850,"dark")):
            pg=await b.new_page(viewport=dict(width=w,height=h),color_scheme=th)
            pg.on("pageerror",lambda e:print("ERR",e))
            await pg.goto("file:///home/claude/prototype/index.html#cases",wait_until="domcontentloaded")
            for v in ("cases","compare","rules","review"):
                await pg.evaluate(f"location.hash='{v}'"); await pg.wait_for_timeout(250)
                print(w,v,await pg.evaluate("[document.documentElement.scrollWidth,innerWidth]"))
                await pg.screenshot(path=f"/tmp/{v}_{w}.png",full_page=(v!="rules"))
            await pg.click("[data-r=start]")
            for i in range(20):
                for k,x in (("match","match"),("follow","yes"),("real","yes")): await pg.check(f"[name={k}][value={x}]")
                if i==0:
                    print("leak before lock:",await pg.locator("#v-review .verdict").count(), await pg.locator("#v-review mark").count())
                await pg.click("#rf [type=submit]")
                if i==0: await pg.screenshot(path=f"/tmp/locked_{w}.png",full_page=True)
                await pg.check("[name=agree][value=partly]"); await pg.click("#rf [type=submit]")
            print("end:",await pg.inner_text("#v-review h1"))
            async with pg.expect_download() as d: await pg.click("[data-r=csv]")
            t=open(await (await d.value).path()).read(); print(t.count("\n"),t[:300])
        await b.close()
asyncio.run(main())
