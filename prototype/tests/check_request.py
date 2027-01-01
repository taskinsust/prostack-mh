import asyncio
from playwright.async_api import async_playwright
URL="https://docs.google.com/forms/d/e/KIT/viewform"
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"])
        for (w,h,th) in ((1280,900,"light"),(400,850,"dark")):
            for opened in (False,True):
                pg=await b.new_page(viewport=dict(width=w,height=h),color_scheme=th); errs=[]; pg.on("pageerror",lambda e:errs.append(str(e))); await pg.route("**/*google*/**",lambda r:r.abort())
                if opened:
                    async def swap(r): await r.fulfill(body=(await (await r.fetch()).text()).replace('REQUEST_FORM = ""',f'REQUEST_FORM = "{URL}"'),content_type="text/javascript")
                    await pg.route("**/forms.js",swap)
                await pg.goto("http://localhost:8123/index.html"); assert await pg.is_visible("#kitlink")==opened
                if opened: await pg.click("#kitlink")
                else: await pg.evaluate("location.hash='kit'")
                await pg.wait_for_selector("#v-kit h1"); assert await pg.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert await pg.locator(f'#v-kit a[href="{URL}"]').count()==opened and await pg.locator("#v-kit button[disabled]").count()==(not opened)
                if opened: await pg.screenshot(path=f"/tmp/kit_{w}.png",full_page=True)
                assert not errs,errs; await pg.close()
        await b.close(); print("request page checks passed")
asyncio.run(main())
