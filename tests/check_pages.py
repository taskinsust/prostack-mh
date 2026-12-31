import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"])
        for (w,h,th) in ((1280,900,"light"),(400,850,"dark")):
            pg=await b.new_page(viewport=dict(width=w,height=h),color_scheme=th); pg.on("pageerror",lambda e:print("ERR",e))
            await pg.route("**/*google*/**",lambda r:r.abort())
            await pg.goto("http://localhost:8123/index.html#cases")
            await pg.select_option("#set","test"); print(w,"cases",await pg.locator("#sel option").count(),await pg.inner_text(".verdict"))
            pick=await pg.evaluate("CASES500.find(c=>c.part==='test'&&SAVED[c.id].result==='words_more'&&c.expected==='words_more').id"); await pg.select_option("#sel",str(pick)); await pg.screenshot(path=f"/tmp/c500_{w}.png",full_page=True)
            await pg.click("[data-by=rules]"); print("rules view:",(await pg.inner_text(".verdict"))[:60])
            for v in ("compare","rules","try"):
                await pg.evaluate(f"location.hash='{v}'"); await pg.wait_for_timeout(200); print(v,await pg.evaluate("[document.documentElement.scrollWidth,innerWidth]")); await pg.screenshot(path=f"/tmp/n_{v}_{w}.png",full_page=True)
            async def go(t,tick=True):
                await pg.fill("#own",t); await pg.set_checked("#madeup",tick); await pg.click("#go"); await pg.wait_for_function("document.querySelector('#out').innerHTML||(document.querySelector('#goMsg').textContent&&!/Loading|Reading/.test(document.querySelector('#goMsg').textContent))",timeout=60000)
                return (await pg.inner_text("#goMsg")) or (await pg.inner_text("#out"))[:330].replace("\n"," | ")
            print("short:",await go("I am sad")); print("long:",await go("I am so tired "*40)); print("mail:",await go("I am tired and it is me at bob@x.com so I just do not know what to do about this")); print("lang:",await go("Bonjour je suis tres fatigue et je dors mal depuis longtemps avec beaucoup de choses difficiles chaque jour")); print("untick:",await go("I am tired and I do not sleep at all and it is just so hard for me to go on like this",False))
            for i in range(3):
                await pg.click("#eg"); await pg.click("#go"); await pg.wait_for_function("document.querySelector('#out').innerHTML",timeout=60000); print("EX",i,(await pg.inner_text("#out"))[:420].replace("\n"," | "))
                if i==0: await pg.screenshot(path=f"/tmp/live_{w}.png",full_page=True)
            t="I am fine at work and I like my team, but some nights I go to bed hoping I won't wake up, and it is hard."
            print("SAFE",await go(t)); print("help shown",await pg.locator(".help").count())
        await b.close()
asyncio.run(main())
