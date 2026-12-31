// Petit outil pour tests/test_pilotage.py : ouvre le tableau de bord dans un vrai navigateur et renvoie ce qu'on y lit.
// Sans Playwright sur la machine, il sort avec le code 3 et le test est ignoré.
let chromium;
try { ({ chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')); } catch { process.exit(3); }
const [url, question, pick = '24', act = ''] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch(), out = { errors: [] };
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.on('pageerror', e => out.errors.push(String(e)));
    await page.goto(url);
    await page.waitForFunction(() => document.querySelector('#percent')?.textContent.includes('%') && document.querySelector('#errplot svg, #errplot .empty'));
    const text = sel => page.locator(sel).first().innerText();
    const clean = s => s.replace(/[\u00a0\u202f]/g, ' ').replace(/\s+/g, ' ').trim();
    out.pill = clean(await text('#pill')); out.percent = clean(await text('#percent')); out.plan = clean(await text('#plan1')) + ' | ' + clean(await text('#plan2'));
    out.clock = clean(await text('#clock')); out.title = await page.title(); out.session = clean(await text('#sestitle')) + ' | ' + clean(await text('#sesnote'));
    out.tiles = await page.locator('#tiles .tile').evaluateAll(els => els.map(e => e.innerText.replace(/[\u00a0\u202f]/g, ' ').replace(/\s+/g, ' ').trim()));
    out.heatbar = await page.locator('#t-chaleur .bar').getAttribute('data-s');
    out.score = clean(await text('#score')); out.levels = clean(await text('#levels'));
    out.soon = {};
    for (const id of ['notesoon', 'errsoon']) out.soon[id] = await page.locator(`#${id}`).evaluate(e => ({ dots: e.querySelectorAll('circle').length, band: !!e.querySelector('.band'), dashed: !!e.querySelector('.fl'), labels: [...e.querySelectorAll('text.val')].map(t => t.textContent), tips: [...e.querySelectorAll('title')].map(t => t.textContent), empty: e.querySelector('.empty')?.textContent || '' }));
    out.soonsay = { note: clean(await page.locator('#notesoonsay').innerText()), erreur: clean(await page.locator('#errsoonsay').innerText()) };
    out.soontable = await page.locator('#notesoontable tr').evaluateAll(rows => rows.map(r => [...r.cells].map(c => c.textContent).join(' ').replace(/[\u00a0\u202f]/g, ' ')));     // tableau replié : son texte, pas son affichage
    out.rivals = (await page.locator('#rivals tr').allInnerTexts()).map(clean); out.rivalsShown = await page.locator('#rivals').isVisible();
    out.rank = (await page.locator('#scale tr.here').allInnerTexts()).map(clean); out.scale = await page.locator('#scale tr').count();
    out.here = (await page.locator('#guide tr.here').allInnerTexts()).map(clean); out.guide = await page.locator('#guide tr').count();
    out.future = (await page.locator('#future tr').allInnerTexts()).map(clean); out.futureShown = await page.locator('#future').isVisible(); out.futurenote = clean(await text('#futurenote'));
    out.facts = clean(await text('#facts')); out.reads = clean(await text('#reads')); out.lessons = (await page.locator('#lessonnote').isVisible()) ? clean(await text('#lessonnote')) : ''; out.said = clean(await text('#said')); out.log = await text('#log');
    out.charts = {};
    for (const id of ['errplot', 'examplot', 'tempplot']) out.charts[id] = await page.locator(`#${id}`).evaluate(e => ({ line: (e.querySelector('.ln')?.getAttribute('d') || '').split('L').length, dots: e.querySelectorAll('.d2').length, ref: !!e.querySelector('.ref'), end: e.querySelector('text.end')?.textContent }));
    // le survol : la bulle dit la valeur à cet endroit, et les flèches du clavier font pareil
    if (await page.locator('#errplot svg').count()) {
      const box = await page.locator('#errplot svg').boundingBox();
      await page.mouse.move(box.x + box.width * .5, box.y + box.height * .5);
      out.tip = clean(await text('#errplot .tip'));
      await page.mouse.move(5, 5);
      out.tipGone = await page.locator('#errplot .tip').isHidden();
    } else out.errempty = clean(await text('#errplot .empty'));
    await page.locator('#tempplot svg').focus(); await page.keyboard.press('ArrowLeft');
    out.tipKeys = clean(await text('#tempplot .tip'));
    if (await page.locator('#errtable summary').isVisible()) { await page.locator('#errtable summary').click(); out.table = await page.locator('#errtable tr').count(); }
    // une question pendant l'entraînement
    out.askable = await page.locator('#askform').isVisible();
    if (out.askable && question) {
      await page.fill('#question', question); await page.click('#asksend');
      await page.waitForFunction(q => document.querySelector('#said').textContent === q.toUpperCase(), question, { timeout: 15000 });
      out.answer = clean(await text('#asked')) + ' -> ' + clean(await text('#said'));
    }
    // le zoom des courbes (act = « zoom:2 » pour les deux dernières heures)
    out.zooms = await page.locator('#zoom button').allTextContents();
    if (act.startsWith('zoom:')) {
      const seen = async () => { const got = {}; for (const id of ['errplot', 'examplot', 'tempplot']) got[id] = await page.locator(`#${id}`).evaluate(e => ({ line: (e.querySelector('.ln')?.getAttribute('d') || '').split('L').length, dots: e.querySelectorAll('.d2').length, empty: (e.querySelector('.empty')?.textContent || '') })); return got; };
      out.zoomed = {};
      for (const hours of act.slice(5).split(',')) {
        await page.click(`#zoom button[data-v="${hours}"]`); await page.waitForTimeout(1300);
        out.zoomed[hours] = { ...(await seen()), note: clean(await text('#zoomnote')), pressed: await page.locator('#zoom button[aria-pressed="true"]').allTextContents(), rows: await page.locator('#errtable tr').count() };
      }
    }
    // parler aux IA : la même question pour Jaris et pour le modèle de comparaison (act = « parler:la question »)
    out.talkers = await page.locator('#talkers h3').allTextContents();
    if (act.startsWith('parler:')) {
      const ask = act.slice(7);
      await page.fill('#talkq', ask); await page.click('#talksend');
      await page.waitForFunction(() => [...document.querySelectorAll('#talkers .said')].every(e => e.textContent && e.textContent !== 'Il réfléchit…'), null, { timeout: 20000 });
      out.talk = { asked: clean(await text('#talkasked')), said: await page.locator('#talkers .said').allTextContents(), note: clean(await text('#talknote')), askable: await page.locator('#askform').isVisible(),
        asknote: clean(await text('#asknote')) };
    }
    // l'examen officiel : deux cases (rapide, complet), chacune avec ses boutons, le temps qu'il reste, son graphique et sa courbe
    const exam = mode => page.locator(`#off-${mode}`).evaluate((e, mode) => {
      const tidy = s => (s || '').replace(/[\u00a0\u202f]/g, ' ').replace(/\s+/g, ' ').trim(), seen = x => !!x && !x.hidden, q = name => e.querySelector(`#${name}-${mode}`);
      const knob = name => { const b = q(name); return seen(b) ? { text: tidy(b.textContent), off: b.disabled } : null; };
      return { title: tidy(q('offtitle').textContent), go: knob('offgo'), refs: knob('offrefs'), stop: knob('offstop'), say: tidy(q('offsay').textContent), bar: seen(q('offbar')) ? q('offbar').querySelector('i').style.width : '',
        crash: seen(q('offcrash')) ? q('offcrash').textContent : '', legend: seen(q('offlegend')), empty: tidy(q('duel').querySelector('.empty')?.textContent),
        blocks: [...q('duel').querySelectorAll(':scope > div')].map(b => ({ title: tidy(b.querySelector('h3').textContent), rows: [...b.querySelectorAll('.levels > div')].map(r => ({ text: tidy(r.innerText), me: !!r.querySelector('.meter.me'),
          width: r.querySelector('.meter i')?.style.width || '', chance: r.querySelector('.meter b')?.style.left || '', tip: r.title })) })),
        table: [...q('offtable').querySelectorAll('tr')].map(r => tidy([...r.cells].map(c => c.textContent).join(' | '))), note: tidy(q('offnote').textContent),
        curve: { points: q('offplot').querySelector('.ln') ? q('offplot').querySelector('.ln').getAttribute('d').split('L').length : 0, end: tidy(q('offplot').querySelector('text.end')?.textContent),
          refs: [...q('offplot').querySelectorAll('text')].map(t => tidy(t.textContent)).filter(t => t.includes(' : ')), low: q('offplot').querySelectorAll('.ref.low').length, empty: tidy(q('offplot').querySelector('.empty')?.textContent),
          table: [...q('offcurve').querySelectorAll('tr')].map(r => tidy([...r.cells].map(c => c.textContent).join(' | '))) } };
    }, mode);
    const official = async () => ({ shown: await page.locator('#official').isVisible(), intro: clean(await page.locator('#offintro').textContent()), rapide: await exam('rapide'), complet: await exam('complet'),
      mainOff: await page.locator('#main').isDisabled() });
    out.official = await official();
    if (act && !act.startsWith('parler:') && !act.startsWith('zoom:')) {                    // « go », « refs » ou « stop », pour l'examen rapide ; « go-complet »… pour le complet
      const [what, mode = 'rapide'] = act.split('-');
      await page.click(`#off${what}-${mode}`); await page.waitForTimeout(700);
      out.officialAfter = await official();
    }
    // les boutons
    out.main = (await page.locator('#main').isVisible()) ? clean(await text('#main')) : ''; out.pickers = await page.locator('#hours button').count();
    if (out.pickers) { out.durations = await page.locator('#hours button').allInnerTexts(); await page.click(`#hours button[data-v="${pick}"]`); await page.click('#power button[data-v="0.5"]'); out.hint = clean(await text('#hourslabel')); }
    if (out.main && await page.locator('#main').isEnabled()) {
      await page.click('#main'); await page.waitForTimeout(600);
      out.after = { pill: clean(await text('#pill')), main: (await page.locator('#main').isVisible()) ? clean(await text('#main')) : '', off: await page.locator('#main').isDisabled().catch(() => null), note: clean(await text('#sesnote')) };
    }
    out.overflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
    await page.setViewportSize({ width: 400, height: 800 }); await page.waitForTimeout(1300);
    out.narrow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
  } finally { await browser.close(); }
  console.log(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
