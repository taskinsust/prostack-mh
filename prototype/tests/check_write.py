import asyncio,urllib.parse
from playwright.async_api import async_playwright
GOOD="Honestly it's nothing, I just don't sleep much & I've stopped going out with my friends because I can't face it #tired"
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"])
        for (w,h,th) in ((1280,900,"light"),(400,850,"dark")):
            for opened in (False,True):
                pg=await b.new_page(viewport=dict(width=w,height=h),color_scheme=th); pg.on("pageerror",lambda e:print("ERR",e)); await pg.route("**/*google*/**",lambda r:r.abort())
                if opened:
                    async def swap(r):
                        t=await (await r.fetch()).text(); t=t.replace('STATEMENT_FORM = ""','STATEMENT_FORM = "https://docs.google.com/forms/d/e/ST/viewform?usp=pp_url&entry.1=__TEXT__&entry.2=__IDEA__&entry.3=__PROBLEMS__&entry.4=__ENGLISH__"'); await r.fulfill(body=t,content_type="text/javascript")
                    await pg.route("**/forms.js",swap)
                await pg.goto("http://localhost:8123/index.html"); assert await pg.is_visible("#writelink")==opened
                await pg.evaluate("location.hash='write'"); await pg.wait_for_selector("#wText"); assert await pg.evaluate("document.documentElement.scrollWidth<=innerWidth")
                kinds=[]
                for _ in range(10): kinds.append(await pg.is_visible("#wPick")); await pg.click("#wNext")
                assert sum(kinds)==5,kinds
                while not await pg.is_visible("#wPick"): await pg.click("#wNext")
                async def go(t): await pg.fill("#wText",t); await pg.click("#wGo"); return await pg.inner_text("#wOut")
                assert "15 words" in await go("too short"); assert "two problems" in await go(GOOD)
                await pg.check("[value=phq1]"); await pg.check("[value=phq3]"); assert "both boxes" in await go(GOOD)
                await pg.check("#wOwn"); await pg.check("#wOk")
                assert "self-harm" in await go(GOOD+" and I want to die"); assert await pg.locator("#wHelp .help").count()==1
                assert "email" in await go(GOOD+" a@b.co"); out=await go(GOOD); assert await pg.locator("#wHelp .help").count()==0
                if not opened: assert "isn't open yet" in out; continue
                u=urllib.parse.parse_qs(urllib.parse.urlsplit(await pg.get_attribute("#wOut a","href")).query); assert u["entry.1"]==[GOOD] and u["entry.3"]==["phq1 phq3"] and u["entry.4"]==["not said"] and u["entry.2"][0][0]=="H",u
                await pg.screenshot(path=f"/tmp/write_{w}.png",full_page=True)
                await pg.fill("#wText",GOOD+" x"); assert await pg.locator("#wOut a").count()==0
                await pg.click("#wGo"); await pg.click("#wAgain"); assert await pg.input_value("#wText")=="" and not await pg.is_checked("#wOwn")
                await pg.close()
        await b.close(); print("write page checks passed")
asyncio.run(main())
