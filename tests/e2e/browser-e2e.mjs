/**
 * Full Real-Browser Headless Chromium E2E Suite for Elder Seals.
 *
 * Runs against the production `dist/` bundle served via `vite preview` and verifies:
 * 1. Security hygiene (0 plaintext ward passphrases / 0 private paths in repo & dist)
 * 2. Passphrase Ward Gate security on Desktop (1440x900) & Phone (390x844)
 * 3. Desktop Solo 4-Investigator playthrough (1280x720 & 1440x900):
 *    - 0px BoardMap SVG getBoundingClientRect() shift across Actions, Event Theater,
 *      Targeting, Threat Lens, Floating Chronicle, and Inline Guard Strip
 *    - Team Inventory rail chips + 4-town Seal-Readiness strip + All Hands modal
 *    - Configurable Safe Undo Lobby switch & live Undo rollback
 *    - Dual-Tab Public Deck Ledger + Weighted Event Theater + Archive JSONL export
 * 4. Automatic Phone UI (390x844 portrait + 844x390 landscape):
 *    - 0px horizontal overflow, 0px vertical map shift between Actions & Event Theater
 *    - Touch zoom/pan micro-controls (+, -, Fit, Me) mutating SVG viewBox cleanly
 *    - Expandable Hand and Team & Seals bottom sheets
 *    - Mobile Lobby (Host New Table + Join Friend's Table) & landscape 3x3 thumb dock
 * 5. Live 2-Tab Friend-as-Host (Desktop "Sarah", 1440x900) + Phone-as-Guest
 *    (390x844, "Logan") Online WebRTC Sync:
 *    - Arbitrary friend hosts via Host New Table -> Phone guest opens ?room=, unlocks
 *      Ward Gate, auto-joins, readies up, launches, receives synced Event Theater &
 *      WebRTC Map Ping (0px map shift), and acts on Turn 2 using one-thumb pills!
 * 6. Zero console errors and zero uncaught page errors across every viewport.
 *
 * Usage:
 *   ELDER_SEALS_WARD_PASS="<passphrase>" node tests/e2e/browser-e2e.mjs
 */

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { launchBrowser } from './cdp-browser.mjs';

const REPO_ROOT = resolve('.');
const WARD_PASS = (process.env.ELDER_SEALS_WARD_PASS ?? '').trim();
const GM_PASS = (process.env.ELDER_SEALS_GM_PASS ?? '').trim();
const SCREENSHOT_DIR = process.env.E2E_SCREENSHOT_DIR ? resolve(process.env.E2E_SCREENSHOT_DIR) : null;
const SKIP_WEBRTC = process.env.E2E_SKIP_WEBRTC === '1';
const LEGACY_WARD_HASH = '19542b1046e1b95a001975b11093d07d136828c1ed4530e56d69f69fa51172b4';
const DEFAULT_GM_HASH = 'a16e5a47f5a94dfc68ef79e60a9d3f05cea70ff2b1101be66f004bd47412613b';

if (!WARD_PASS) {
  throw new Error(
    'ELDER_SEALS_WARD_PASS environment variable is required to run browser E2E tests.',
  );
}

if (!existsSync(join(REPO_ROOT, 'dist', 'index.html'))) {
  throw new Error('dist/index.html not found. Run `npm run build` before browser E2E.');
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function sha256(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function auditRepoAndDistSecurity() {
  const targets = ['src', 'dist', 'docs', 'tests', 'scripts', 'public/ai', 'rl', '.github', 'README.md'];
  const skipDirs = new Set(['node_modules', '.git', 'checkpoints', '__pycache__', '.venv', '.numba_cache', 'traces']);
  const exts = new Set(['.ts', '.tsx', '.js', '.mjs', '.cjs', '.py', '.css', '.html', '.json', '.md', '.yml', '.yaml', '.svg']);
  const files = [];

  const walk = (p) => {
    if (!existsSync(p)) return;
    if (p.endsWith('README.md')) {
      files.push(p);
      return;
    }
    for (const entry of readdirSync(p, { withFileTypes: true })) {
      const full = join(p, entry.name);
      if (entry.isDirectory()) {
        if (skipDirs.has(entry.name)) continue;
        walk(full);
      } else if (entry.isFile()) {
        const dot = entry.name.lastIndexOf('.');
        const ext = dot >= 0 ? entry.name.slice(dot).toLowerCase() : '';
        if (exts.has(ext)) files.push(full);
      }
    }
  };

  for (const t of targets) walk(join(REPO_ROOT, t));

  const forbiddenDigests = new Set([sha256(WARD_PASS.toLowerCase()), LEGACY_WARD_HASH, DEFAULT_GM_HASH]);
  if (GM_PASS) {
    forbiddenDigests.add(sha256(GM_PASS));
    forbiddenDigests.add(sha256(GM_PASS.toLowerCase()));
  }
  const lowerPass = WARD_PASS.toLowerCase();
  const lowerGm = GM_PASS.toLowerCase();
  const tokenRe = /[A-Za-z0-9][A-Za-z0-9_-]{5,39}/g;
  const leaks = [];

  for (const f of files) {
    const content = readFileSync(f, 'utf8');
    const lc = content.toLowerCase();
    if (lc.includes(lowerPass)) {
      leaks.push(`Plaintext ELDER_SEALS_WARD_PASS found in ${f}`);
    }
    if (lowerGm.length >= 4 && lc.includes(lowerGm)) {
      leaks.push(`Plaintext ELDER_SEALS_GM_PASS found in ${f}`);
    }
    const seen = new Set();
    let m;
    tokenRe.lastIndex = 0;
    while ((m = tokenRe.exec(content)) !== null) {
      const raw = m[0];
      const tok = raw.toLowerCase();
      if (seen.has(raw) && seen.has(tok)) continue;
      seen.add(raw);
      seen.add(tok);
      if (
        forbiddenDigests.has(sha256(raw)) ||
        forbiddenDigests.has(sha256(tok)) ||
        forbiddenDigests.has(sha256(raw.toUpperCase()))
      ) {
        leaks.push(`Forbidden credential token hash match in ${f}`);
      }
    }
  }
  assert.deepEqual(leaks, [], `Security leak(s) detected: ${leaks.join('; ')}`);

  // Pass 7 Performance Regression Gate: assert zero heavy live SVG filters / SMIL animateMotion / screen blend in src/ & dist/
  const perfForbidden = [
    { name: 'feTurbulence', re: /feTurbulence/i },
    { name: 'feDiffuseLighting', re: /feDiffuseLighting/i },
    { name: '<animateMotion', re: /<animateMotion/i },
    { name: 'mix-blend-mode: screen', re: /mix-?blend-?mode['"]?\s*[:=]\s*['"]?screen/i },
  ];
  const perfHits = [];
  for (const f of files) {
    if (!f.includes(`${join(REPO_ROOT, 'src')}`) && !f.includes(`${join(REPO_ROOT, 'dist')}`)) continue;
    const content = readFileSync(f, 'utf8');
    for (const rule of perfForbidden) {
      if (rule.re.test(content)) {
        perfHits.push(`${rule.name} found in ${f}`);
      }
    }
  }
  assert.deepEqual(perfHits, [], `Performance regression(s) detected: ${perfHits.join('; ')}`);

  return files.length;
}

async function startPreviewServer() {
  const port = 4173 + Math.floor(Math.random() * 400);
  const viteCli = join(REPO_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  const child = spawn(
    process.execPath,
    [viteCli, 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
    {
      cwd: REPO_ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );

  const url = `http://127.0.0.1:${port}`;
  const start = Date.now();
  while (Date.now() - start < 15000) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        return {
          url,
          async stop() {
            if (process.platform === 'win32' && child.pid) {
              spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
            } else {
              child.kill('SIGTERM');
            }
            await sleep(250);
          },
        };
      }
    } catch {
      // Waiting for preview server to bind.
    }
    await sleep(150);
  }
  child.kill();
  throw new Error('Timed out starting vite preview server.');
}

async function assertZeroOverflow(page, label) {
  const ov = await page.checkOverflow();
  assert.ok(
    ov.overflowX <= 1 && ov.overflowY <= 1,
    `Viewport overflow at ${label} (${ov.innerWidth}x${ov.innerHeight}): scroll=${ov.scrollWidth}x${ov.scrollHeight}`,
  );
  return ov;
}

async function assertZeroHorizontalOverflow(page, label) {
  const ov = await page.checkOverflow();
  assert.ok(
    ov.overflowX <= 1,
    `Horizontal overflow at ${label} (${ov.innerWidth}x${ov.innerHeight}): scrollWidth=${ov.scrollWidth}`,
  );
  return ov;
}

async function assertZeroErrors(page, label) {
  const errs = page.getErrors();
  assert.deepEqual(errs.pageErrors, [], `Page errors during ${label}: ${errs.pageErrors.join(' | ')}`);
  assert.deepEqual(
    errs.consoleErrors,
    [],
    `Console errors during ${label}: ${errs.consoleErrors.join(' | ')}`,
  );
}

async function getBoardMapRect(page) {
  const rect = await page.eval(() => {
    const svg = document.querySelector('svg[aria-label*="Maine coast"]');
    if (!svg) return null;
    const r = svg.getBoundingClientRect();
    return {
      top: Math.round(r.top),
      left: Math.round(r.left),
      width: Math.round(r.width),
      height: Math.round(r.height),
    };
  });
  assert.ok(rect && rect.width > 200 && rect.height > 150, 'BoardMap SVG not rendered');
  return rect;
}

function assertZeroMapShift(baseRect, currentRect, label) {
  const dx = Math.abs(currentRect.left - baseRect.left);
  const dy = Math.abs(currentRect.top - baseRect.top);
  const dw = Math.abs(currentRect.width - baseRect.width);
  const dh = Math.abs(currentRect.height - baseRect.height);
  assert.equal(
    dx + dy + dw + dh,
    0,
    `BoardMap shifted during ${label}: base=${JSON.stringify(baseRect)} current=${JSON.stringify(currentRect)}`,
  );
}

async function unlockWardOnPage(page, passphrase) {
  await page.waitFor(() => Boolean(document.querySelector('#ward')), {
    label: 'Ward Gate input (#ward)',
  });
  await page.fill('#ward', passphrase);
  await page.clickSelector('button[type="submit"]');
  await page.waitFor(() => !document.querySelector('#ward'), {
    label: 'Ward Gate to unlock',
  });
}

async function maybeCapture(page, filename) {
  if (!SCREENSHOT_DIR) return null;
  const target = join(SCREENSHOT_DIR, filename);
  await page.screenshot(target);
  return target;
}

async function endActionsWithGuard(page) {
  await page.clickButtonByText('End Actions');
  await sleep(120);
  await page.eval(() => {
    const confirm = document.querySelector('[data-guard-confirm]');
    if (confirm instanceof HTMLElement) confirm.click();
  });
}

async function resolveAnyPendingPrompt(page) {
  return page.eval(() => {
    const guardConfirm = document.querySelector('[data-guard-confirm]');
    if (guardConfirm instanceof HTMLElement) {
      guardConfirm.click();
      return 'guard:confirm';
    }

    const promptChoice = document.querySelector('[data-prompt-choices] button:not([disabled])');
    if (promptChoice instanceof HTMLElement) {
      promptChoice.click();
      return 'phone:prompt_choice';
    }

    const bannerTitles = [
      'The Shoggoth Hesitates',
      'A Mind Restored',
      'Atlach-Nacha Spins',
      'Another Dread Rising Looms',
    ];
    for (const title of bannerTitles) {
      const region = document.querySelector(`section[role="region"][aria-label="${title}"]`);
      if (region) {
        const btn = [...region.querySelectorAll('button')].find((b) => !b.hasAttribute('disabled'));
        if (btn) {
          btn.click();
          return `banner:${title}`;
        }
      }
    }

    const dialog = document.querySelector('[role="dialog"]');
    if (dialog) {
      const heading = (dialog.querySelector('h2')?.textContent ?? '').trim();
      const buttons = [...dialog.querySelectorAll('button')].filter(
        (b) =>
          !b.hasAttribute('disabled') &&
          !/close|study the board/i.test(`${b.getAttribute('aria-label') ?? ''} ${b.textContent ?? ''}`),
      );

      const confirm = buttons.find((b) =>
        /accept the loss|surrender the cards|close the folio|continue|confirm|discard/i.test(
          b.textContent ?? '',
        ),
      );
      if (confirm) {
        confirm.click();
        return `dialog:${heading}`;
      }

      const moreBtn = buttons.find((b) => /^More,/i.test(b.getAttribute('aria-label') ?? ''));
      if (moreBtn) {
        moreBtn.click();
        return `dialog_more:${heading}`;
      }

      const cardChip = buttons.find((b) => b.getAttribute('aria-pressed') === 'false');
      if (cardChip) {
        cardChip.click();
        return `dialog_chip:${heading}`;
      }

      const fallback = buttons.find((b) => b.classList.contains('gilt-btn')) ?? buttons[0];
      if (fallback) {
        fallback.click();
        return `dialog_fallback:${heading}`;
      }
    }
    return null;
  });
}

async function main() {
  const summary = {
    securityFilesScanned: 0,
    wardGateVerified: false,
    zeroShiftDesktopVerified: false,
    zeroShiftPhoneVerified: false,
    phonePortraitVerified: false,
    phoneLandscapeVerified: false,
    teamInventoryVerified: false,
    safeUndoVerified: false,
    deckLedgerVerified: false,
    solo4pVerified: false,
    eventTheaterVerified: false,
    archiveJsonlVerified: false,
    friendHostPhoneGuestWebRtcVerified: false,
    webrtcMapPingVerified: false,
    unlimitedSpectatorsVerified: false,
    lateJoinPhoneSpectatorVerified: false,
    spectatorPingVerified: false,
    seatHandoffAndProxyVerified: false,
    keeperGmConsoleVerified: false,
    splitBundleVerified: false,
    pass9PreferencesAndCalloutsVerified: false,
    pass9PresenceToastsVerified: false,
    pass9ErrorBoundaryVerified: false,
    pass10WinnableDealsVerified: false,
    pass10LazyAiCoachVerified: false,
    pass10WatchBotsVerified: false,
    pass10EndGameCinemaVerified: false,
    pass10SpawnCausePillVerified: false,
    perfRegressionGatePassed: true,
    viewportsChecked: [],
    mapRects: {},
    metrics: {},
    screenshots: {},
  };

  summary.securityFilesScanned = auditRepoAndDistSecurity();
  console.log(`[1/7] Security scan passed: 0 leaks across ${summary.securityFilesScanned} files.`);

  // Pass 9 Cold-Load Split Bundle Check
  const assetFiles = readdirSync(join(REPO_ROOT, 'dist', 'assets'));
  const jsChunks = assetFiles
    .filter((f) => f.endsWith('.js'))
    .map((f) => ({ name: f, bytes: readFileSync(join(REPO_ROOT, 'dist', 'assets', f)).byteLength }));
  const entryChunk = jsChunks.find((c) => /^index-.*\.js$/i.test(c.name));
  const reactChunk = jsChunks.find((c) => /^vendor-react-.*\.js$/i.test(c.name));
  const peerChunk = jsChunks.find((c) => /^vendor-peerjs-.*\.js$/i.test(c.name));
  const iconsChunk = jsChunks.find((c) => /^vendor-icons-.*\.js$/i.test(c.name));
  const aiChunk = jsChunks.find((c) => /^ai-.*\.js$/i.test(c.name));
  const cinemaChunk = jsChunks.find((c) => /^EndGameCinema-.*\.js$/i.test(c.name));
  assert.ok(entryChunk, 'Missing main entry index-*.js chunk in dist/assets/');
  assert.ok(reactChunk, 'Missing split vendor-react-*.js chunk in dist/assets/');
  assert.ok(peerChunk, 'Missing split vendor-peerjs-*.js chunk in dist/assets/');
  assert.ok(iconsChunk, 'Missing split vendor-icons-*.js chunk in dist/assets/');
  assert.ok(aiChunk, 'Missing lazy split ai-*.js chunk in dist/assets/');
  assert.ok(cinemaChunk, 'Missing lazy split EndGameCinema-*.js chunk in dist/assets/');
  assert.ok(existsSync(join(REPO_ROOT, 'dist', 'ai', 'coach_weights.bin')), 'Missing dist/ai/coach_weights.bin');
  assert.ok(existsSync(join(REPO_ROOT, 'dist', 'ai', 'coach_manifest.json')), 'Missing dist/ai/coach_manifest.json');
  assert.ok(existsSync(join(REPO_ROOT, 'dist', 'ai', 'winnable_seeds.json')), 'Missing dist/ai/winnable_seeds.json');
  assert.ok(jsChunks.length >= 8, `Expected >= 8 split JS chunks, found ${jsChunks.length}`);
  assert.ok(
    entryChunk.bytes < 500 * 1024,
    `Main entry chunk exceeds 500 kB budget: ${(entryChunk.bytes / 1024).toFixed(1)} kB`,
  );
  summary.splitBundleVerified = true;
  summary.metrics.bundle = {
    jsChunkCount: jsChunks.length,
    entryKb: Number((entryChunk.bytes / 1024).toFixed(1)),
    vendorReactKb: Number((reactChunk.bytes / 1024).toFixed(1)),
    vendorPeerjsKb: Number((peerChunk.bytes / 1024).toFixed(1)),
    vendorIconsKb: Number((iconsChunk.bytes / 1024).toFixed(1)),
    lazyAiKb: Number((aiChunk.bytes / 1024).toFixed(1)),
    lazyCinemaKb: Number((cinemaChunk.bytes / 1024).toFixed(1)),
  };
  console.log(
    `[2/8] Split bundle verified: ${jsChunks.length} JS chunks (entry=${summary.metrics.bundle.entryKb} kB, react=${summary.metrics.bundle.vendorReactKb} kB, peerjs=${summary.metrics.bundle.vendorPeerjsKb} kB, icons=${summary.metrics.bundle.vendorIconsKb} kB, lazyAi=${summary.metrics.bundle.lazyAiKb} kB, lazyCinema=${summary.metrics.bundle.lazyCinemaKb} kB).`,
  );

  const server = await startPreviewServer();
  const browser = await launchBrowser();

  try {
    // -----------------------------------------------------------------------
    // TEST 1: Passphrase Ward Gate Security (Desktop 1440x900 + Phone 390x844)
    // -----------------------------------------------------------------------
    const wardPage = await browser.newPage({ width: 1440, height: 900 });
    try {
      await wardPage.goto(server.url);
      await wardPage.waitFor(() => Boolean(document.querySelector('#ward')), {
        label: 'Initial Ward Gate',
      });
      await assertZeroOverflow(wardPage, 'Ward Gate 1440x900');

      await wardPage.goto(`${server.url}/?fixture=midgame_crisis&view=tabletop`);
      assert.equal(
        await wardPage.eval(() => Boolean(document.querySelector('#ward'))),
        true,
        '?fixture= bypassed Ward Gate in production dist!',
      );

      await wardPage.goto(`${server.url}/?room=CASCO-4821`);
      const inviteBanner = await wardPage.eval(() => ({
        hasInput: Boolean(document.querySelector('#ward')),
        statusText: document.querySelector('[role="status"]')?.textContent ?? '',
      }));
      assert.equal(inviteBanner.hasInput, true, '?room= bypassed Ward Gate!');
      assert.match(inviteBanner.statusText, /CASCO-4821/, 'Ward Gate missing room invite banner!');

      // Check Phone 390x844 Ward Gate layout & zero horizontal overflow
      await wardPage.setViewport(390, 844);
      await sleep(150);
      await assertZeroHorizontalOverflow(wardPage, 'Ward Gate 390x844');
      summary.viewportsChecked.push('WardGate@390x844');

      await wardPage.setViewport(1440, 900);
      await wardPage.fill('#ward', 'not-the-real-passphrase');
      await wardPage.clickSelector('button[type="submit"]');
      await wardPage.waitFor(
        () => (document.querySelector('#ward-error')?.textContent ?? '').includes('not the ward'),
        { label: 'Wrong passphrase refusal alert' },
      );

      await wardPage.goto(server.url);
      await unlockWardOnPage(wardPage, WARD_PASS);
      await wardPage.waitFor(
        () => (document.querySelector('h1')?.textContent ?? '').includes('Gather the Expedition'),
        { label: 'Expedition Lobby after Ward unlock' },
      );
      await assertZeroOverflow(wardPage, 'Lobby 1440x900');
      await assertZeroErrors(wardPage, 'Ward Gate security flow');
      summary.wardGateVerified = true;
      summary.viewportsChecked.push('WardGate@1440x900', 'Lobby@1440x900');
      console.log('[3/8] Ward Gate security & bypass hardening verified (Desktop + Phone, 0 errors).');
    } finally {
      await wardPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 2: Desktop Solo 4P + 0px-Shift Map + Team Inventory + Safe Undo + Archive
    // -----------------------------------------------------------------------
    const soloPage = await browser.newPage({ width: 1280, height: 720 });
    try {
      await soloPage.goto(server.url);
      await unlockWardOnPage(soloPage, WARD_PASS);
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-party="4"]')), {
        label: '4-Investigator party selector',
      });

      // Safe Undo Lobby toggle (On -> Off -> On)
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-safe-undo]')), {
        label: 'Safe Undo Lobby switch',
      });
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked')),
        'true',
      );
      await soloPage.clickSelector('[data-safe-undo]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked')),
        'false',
      );
      await soloPage.clickSelector('[data-safe-undo]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked')),
        'true',
      );

      // Pass 10: Winnable Deals Only defaults ON & AI Strategy Coach defaults OFF
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-winnable-deals]')), {
        label: 'Winnable Deals Only Lobby switch',
      });
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-winnable-deals]')?.getAttribute('aria-checked')),
        'true',
        'Winnable Deals Only should default ON',
      );
      await soloPage.clickSelector('[data-winnable-deals]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-winnable-deals]')?.getAttribute('aria-checked')),
        'false',
      );
      await soloPage.clickSelector('[data-winnable-deals]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-winnable-deals]')?.getAttribute('aria-checked')),
        'true',
      );
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-ai-coach-toggle]')?.getAttribute('aria-checked')),
        'false',
        'AI Strategy Coach should default OFF',
      );
      summary.pass10WinnableDealsVerified = true;

      await soloPage.clickSelector('[data-mode="solo"]');
      await soloPage.clickSelector('[data-party="4"]');
      await soloPage.waitFor(() => document.querySelectorAll('[data-seat]').length === 4, {
        label: '4 seated rows in Solo Lobby',
      });
      await soloPage.clickButtonByText('Randomize Party');
      await assertZeroOverflow(soloPage, 'Solo 4P Lobby 1280x720');
      summary.viewportsChecked.push('Solo4PLobby@1280x720');

      await soloPage.clickButtonByText('Launch Expedition');
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { timeoutMs: 5000, label: 'Desktop Intro Event Theater' },
      );
      const rect1280Theater = await getBoardMapRect(soloPage);

      await soloPage.waitFor(
        () => !document.querySelector('[aria-label="Event Theater"]'),
        { timeoutMs: 12000, label: 'Desktop Intro Event Theater auto-completion' },
      );
      await soloPage.waitFor(
        () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        { timeoutMs: 5000, label: 'Desktop ActionDock Walk button ready' },
      );

      const rect1280Actions = await getBoardMapRect(soloPage);
      assertZeroMapShift(rect1280Actions, rect1280Theater, 'Desktop 1280x720 Intro Event Theater');

      await soloPage.clickButtonByText('Walk');
      await sleep(100);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), 'Desktop 1280x720 Walk Targeting');
      await soloPage.clickButtonByText('Walk');

      await soloPage.clickSelector('[data-lens-toggle]');
      await sleep(100);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), 'Desktop 1280x720 Threat Lens');
      await soloPage.clickSelector('[data-lens-toggle]');

      await soloPage.clickSelector('[data-chronicle-toggle]');
      await sleep(150);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), 'Desktop 1280x720 Floating Chronicle');
      await soloPage.clickSelector('[data-chronicle-toggle]');

      await soloPage.clickButtonByText('End Actions');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-guard-cancel]')), {
        label: 'Desktop Inline End Actions guard strip',
      });
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), 'Desktop 1280x720 Inline Guard Strip');
      await soloPage.clickSelector('[data-guard-cancel]');
      await sleep(100);

      summary.mapRects['desktop_1280x720'] = rect1280Actions;
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1280x720');
      summary.viewportsChecked.push('Solo4PTabletop@1280x720');

      // Pass 9: Desktop SessionMenu Table Preferences (Fun Animations, Wake Lock, Haptics, Volume)
      await soloPage.clickSelector('[data-session]');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-table-preferences]')), {
        label: 'Desktop Table Preferences section in SessionMenu',
      });
      await sleep(220);
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-fun-animations]')?.getAttribute('aria-checked')),
        'true',
        'Fun Animations should default ON',
      );
      assert.ok(
        await soloPage.eval(
          () =>
            Boolean(document.querySelector('[data-wake-lock]')) &&
            Boolean(document.querySelector('[data-haptics-toggle]')) &&
            Boolean(document.querySelector('[data-sound-volume]')),
        ),
        'Missing Wake Lock, Haptics, or Sound Volume control in Desktop Table Preferences',
      );
      await soloPage.clickSelector('[data-fun-animations]');
      assert.equal(
        await soloPage.eval(() => window.localStorage.getItem('elder_seals.fun_callouts.v1')),
        'false',
        'Fun Animations OFF not persisted to localStorage',
      );
      await soloPage.clickSelector('[data-fun-animations]');
      assert.equal(
        await soloPage.eval(() => window.localStorage.getItem('elder_seals.fun_callouts.v1')),
        'true',
        'Fun Animations ON not persisted to localStorage',
      );
      await assertZeroOverflow(soloPage, 'Desktop SessionMenu Table Preferences 1280x720');
      await soloPage.clickSelector('[data-session]');
      await soloPage.waitFor(() => !document.querySelector('[data-table-preferences]'), {
        label: 'Desktop SessionMenu closed',
      });
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), 'Desktop 1280x720 SessionMenu Toggle');

      assert.equal(await soloPage.eval(() => document.querySelectorAll('[data-seal]').length), 4);

      // All Hands modal at 1280x720 & 1440x900
      await soloPage.clickSelector('[data-all-hands]');
      await soloPage.waitFor(() => document.querySelectorAll('[data-whereabouts]').length === 4, {
        label: 'All Hands 4-investigator columns',
      });
      await sleep(250);
      await assertZeroOverflow(soloPage, 'All Hands 4P Modal 1280x720');
      await soloPage.setViewport(1440, 900);
      await sleep(200);
      await assertZeroOverflow(soloPage, 'All Hands 4P Modal 1440x900');
      summary.teamInventoryVerified = true;
      await soloPage.eval(() => {
        const closeBtn = document.querySelector('[role="dialog"] button[aria-label="Close"]');
        if (closeBtn instanceof HTMLElement) closeBtn.click();
      });
      await soloPage.waitFor(() => !document.querySelector('[role="dialog"]'), {
        label: 'All Hands closed',
      });

      const rect1440Actions = await getBoardMapRect(soloPage);
      summary.mapRects['desktop_1440x900'] = rect1440Actions;
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1440x900');
      summary.viewportsChecked.push('Solo4PTabletop@1440x900');

      // Safe Undo Walk -> Rollback
      await soloPage.clickButtonByText('Walk');
      const firstHot = await soloPage.waitFor(
        () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
        { label: 'Walk reachable target' },
      );
      await soloPage.clickSelector(`[data-node="${firstHot}"]`);
      await sleep(150);
      await soloPage.eval(() => {
        const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
        if (skip) skip.click();
      });
      await soloPage.waitFor(
        () => document.querySelector('[data-undo]')?.getAttribute('aria-disabled') === 'false',
        { label: 'Undo enabled after Walk' },
      );
      await soloPage.clickSelector('[data-undo]');
      await soloPage.waitFor(
        () => document.querySelector('[data-undo]')?.getAttribute('aria-disabled') === 'true',
        { label: 'Undo disabled after rollback' },
      );
      summary.safeUndoVerified = true;

      // End Actions -> Draw Cards -> Verify 0px shift at 1440x900 during Event Theater
      await endActionsWithGuard(soloPage);
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-phase-command]')), {
        label: 'Draw 2 Player Cards phase command',
      });
      await soloPage.clickSelector('[data-phase-command]');
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { label: 'Desktop Draw Cards Event Theater' },
      );
      assertZeroMapShift(rect1440Actions, await getBoardMapRect(soloPage), 'Desktop 1440x900 Draw Cards Event Theater');
      summary.zeroShiftDesktopVerified = true;

      await soloPage.clickButtonByText('Pause');
      await soloPage.waitFor(
        () => [...document.querySelectorAll('[aria-label="Event Theater"] button')].some((b) => /Resume/i.test(b.textContent ?? '')),
        { label: 'Pause toggled to Resume' },
      );
      await soloPage.clickButtonByText('Fast', { exact: false });
      await soloPage.clickButtonByText('Step Next');
      await sleep(120);
      if (await soloPage.eval(() => Boolean(document.querySelector('[aria-label="Event Theater"]')))) {
        await soloPage.clickButtonByText('Skip All');
      }
      await soloPage.waitFor(() => !document.querySelector('[aria-label="Event Theater"]'), {
        label: 'Event Theater cleared',
      });
      summary.eventTheaterVerified = true;

      // Resolve any post-draw prompt (e.g., hand limit or Dread Rising) before opening Deck Ledger
      for (let i = 0; i < 8; i += 1) {
        const resolved = await resolveAnyPendingPrompt(soloPage);
        if (!resolved) break;
        await sleep(100);
        await soloPage.eval(() => {
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) skip.click();
        });
        await sleep(80);
      }

      // Deck Ledger dual-tab check
      await soloPage.clickSelector('[data-open-discard]');
      await soloPage.waitFor(
        () => /Summoning Waves/i.test(document.querySelector('[role="dialog"]')?.textContent ?? ''),
        { label: 'Dual-Tab Deck Ledger' },
      );
      await soloPage.eval(() => {
        const closeBtn = document.querySelector('[role="dialog"] button[aria-label="Close"]');
        if (closeBtn instanceof HTMLElement) closeBtn.click();
      });
      summary.deckLedgerVerified = true;

      // Complete 4P Solo game to verify Coastal Destruction Defeat Cinema + auto-archive + JSONL export
      let loopGuard = 0;
      let reachedEnd = false;
      let sawLiveCinema = false;
      while (loopGuard < 160) {
        loopGuard += 1;
        const status = await soloPage.eval(() => {
          const cinemaSkip = document.querySelector('[data-cinema-skip]');
          if (cinemaSkip instanceof HTMLElement) {
            cinemaSkip.click();
            return 'cinema_skipped';
          }
          const body = document.body.textContent ?? '';
          if (/Log Game to GitHub DB/i.test(body)) return 'ended';
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) {
            skip.click();
            return 'skipped';
          }
          const guardConfirm = document.querySelector('[data-guard-confirm]');
          if (guardConfirm instanceof HTMLElement) {
            guardConfirm.click();
            return 'guard';
          }
          const phaseBtn = document.querySelector('[data-phase-command]');
          if (phaseBtn && !phaseBtn.hasAttribute('disabled')) {
            phaseBtn.click();
            return 'phase';
          }
          const endBtn = [...document.querySelectorAll('[role="toolbar"] button')].find(
            (b) => /End Actions/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true',
          );
          if (endBtn) {
            endBtn.click();
            return 'end';
          }
          return 'prompt';
        });
        if (status === 'cinema_skipped') {
          sawLiveCinema = true;
          await sleep(120);
          continue;
        }
        if (status === 'ended') {
          reachedEnd = true;
          break;
        }
        if (status === 'prompt') await resolveAnyPendingPrompt(soloPage);
        await sleep(55);
      }
      assert.equal(reachedEnd, true, 'Desktop 4P Solo game did not finish within 160 steps');
      assert.equal(sawLiveCinema, true, 'Expected live EndGameCinema to play and skip cleanly on defeat');

      // Verify Replay Finale button inside EndGameModal replays & skips cinema cleanly
      await soloPage.clickSelector('[data-replay-cinema]');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-cinema="defeat"]')), {
        timeoutMs: 5000,
        label: 'Replay Finale Defeat Cinema mounted',
      });
      await soloPage.clickSelector('[data-cinema-skip]');
      await soloPage.waitFor(() => !document.querySelector('[data-cinema]'), {
        timeoutMs: 3000,
        label: 'Replay Finale dismissed on Skip',
      });

      // Verify 0 KB of AI weights / ai-*.js were fetched during an entire Solo game with AI Coach & Bots OFF!
      const soloAiRequests = soloPage
        .getNetworkRequests()
        .filter((u) => /coach_weights\.bin|coach_manifest\.json|\/assets\/ai-/i.test(u));
      assert.deepEqual(
        soloAiRequests,
        [],
        `AI weights/chunk should NOT load while Coach & Bots are OFF: ${soloAiRequests.join(', ')}`,
      );

      const archiveInfo = await soloPage.eval(() => {
        const raw = window.localStorage.getItem('elder_seals_telemetry_archive_v1');
        return raw ? JSON.parse(raw) : [];
      });
      assert.ok(archiveInfo.length >= 1, 'Finished 4P game was not auto-archived');
      await soloPage.clickButtonByText('Open Study Archive');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-run]')), {
        label: 'Archived run row in Study Archive',
      });
      const exportedJsonl = await soloPage.eval(async () => {
        let capturedBlob = null;
        const origCreate = URL.createObjectURL.bind(URL);
        URL.createObjectURL = (blob) => {
          capturedBlob = blob;
          return origCreate(blob);
        };
        const btn = [...document.querySelectorAll('button')].find((b) =>
          /Export All as JSONL/i.test(b.textContent ?? ''),
        );
        if (!btn) return null;
        btn.click();
        URL.createObjectURL = origCreate;
        return capturedBlob ? await capturedBlob.text() : null;
      });
      assert.ok(exportedJsonl && exportedJsonl.trim().length > 0, 'Export All as JSONL failed');
      await assertZeroErrors(soloPage, 'Desktop Solo 4P');
      summary.solo4pVerified = true;
      summary.archiveJsonlVerified = true;
      summary.metrics.solo4pTurns = archiveInfo[0].turnsPlayed;
      summary.metrics.solo4pActions = archiveInfo[0].totalActions;
      console.log(
        `[4/8] Desktop Solo 4P + 0px-Shift Map + Winnable Deals + 0-KB AI OFF + Defeat Cinema + Archive JSONL verified (${archiveInfo[0].outcome}, ${archiveInfo[0].turnsPlayed}T, 0 errors).`,
      );
    } finally {
      await soloPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 3: Automatic Phone UI (390x844 iPhone Portrait + 844x390 Landscape)
    // -----------------------------------------------------------------------
    const phonePage = await browser.newPage({ width: 390, height: 844 });
    try {
      await phonePage.goto(server.url);
      await unlockWardOnPage(phonePage, WARD_PASS);
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-mode="online"]')), {
        label: 'Phone Lobby rendered',
      });

      // Verify Anyone-Can-Host controls visible on Phone Online Lobby with 0px horizontal overflow
      await phonePage.clickSelector('[data-mode="online"]');
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-host-table]')), {
        label: 'Phone Lobby Host New Table button',
      });
      assert.equal(
        await phonePage.eval(() => Boolean(document.querySelector('#room-code'))),
        true,
        'Phone Lobby missing Join by Code input',
      );
      await assertZeroHorizontalOverflow(phonePage, 'Phone Online Lobby 390x844');
      summary.viewportsChecked.push('PhoneLobby@390x844');

      // Switch to Solo 4P on Phone and launch
      await phonePage.clickSelector('[data-mode="solo"]');
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-party="4"]')), {
        label: 'Phone 4-investigator party toggle',
      });
      await phonePage.clickSelector('[data-party="4"]');
      await phonePage.waitFor(() => document.querySelectorAll('[data-seat]').length === 4, {
        label: 'Phone Lobby 4 seated rows',
      });
      await phonePage.clickButtonByText('Launch Expedition');

      await phonePage.waitFor(() => Boolean(document.querySelector('[data-phone-dock]')), {
        label: 'Automatic Phone Tabletop dock',
      });
      await phonePage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { timeoutMs: 5000, label: 'Phone Intro Event Theater' },
      );

      // Measure Phone 390x844 map rect DURING Event Theater
      const phoneRectTheater = await getBoardMapRect(phonePage);
      await assertZeroOverflow(phonePage, 'Phone Tabletop Theater 390x844');

      // Wait for intro Event Theater to finish (or skip) -> verify 0px vertical map shift!
      await phonePage.eval(() => {
        const skip =
          document.querySelector('[data-skip]') ??
          [...document.querySelectorAll('button')].find((b) =>
            /Skip All/i.test(`${b.textContent ?? ''} ${b.getAttribute('aria-label') ?? ''}`),
          );
        if (skip instanceof HTMLElement) skip.click();
      });
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-stage="guide"]')), {
        label: 'Phone Guide Stage',
      });
      const phoneRectGuide = await getBoardMapRect(phonePage);
      assertZeroMapShift(phoneRectTheater, phoneRectGuide, 'Phone 390x844 Actions vs Event Theater');
      summary.mapRects['phone_390x844'] = phoneRectGuide;
      summary.zeroShiftPhoneVerified = true;
      await assertZeroOverflow(phonePage, 'Phone Tabletop Guide 390x844');
      summary.viewportsChecked.push('PhoneTabletop@390x844');

      // Capture Phone 390x844 tabletop screenshot
      const phoneShot = await maybeCapture(phonePage, 'e2e_pass6_phone_390_tabletop.png');
      if (phoneShot) summary.screenshots.phone390Tabletop = phoneShot;

      // Test Touch Zoom & Fit micro-controls (+, Me, Fit, -) via data-zoom attribute
      const zoomInitial = await phonePage.eval(() =>
        Number(document.querySelector('svg[aria-label*="Maine coast"]')?.getAttribute('data-zoom') ?? '1'),
      );
      await phonePage.clickSelector('button[aria-label="Zoom in"]');
      await phonePage.waitFor(
        (z0) => Number(document.querySelector('svg[aria-label*="Maine coast"]')?.getAttribute('data-zoom') ?? '1') > z0 + 0.15,
        { args: [zoomInitial], timeoutMs: 3000, label: 'Phone Zoom in (+) scales map' },
      );
      await phonePage.clickSelector('button[aria-label="Find my investigator"]');
      await sleep(400);
      await phonePage.clickSelector('button[aria-label="Fit the whole chart"]');
      await phonePage.waitFor(
        () => Math.abs(Number(document.querySelector('svg[aria-label*="Maine coast"]')?.getAttribute('data-zoom') ?? '1') - 1) < 0.05,
        { timeoutMs: 3000, label: 'Phone Fit resets zoom to 1.00' },
      );
      await phonePage.clickSelector('button[aria-label="Zoom out"]');
      await sleep(200);

      // Test Expandable Hand Bottom Sheet
      await phonePage.clickSelector('[data-sheet-tab="hand"]');
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-sheet="hand"]')), {
        label: 'Phone Hand bottom sheet',
      });
      await sleep(300);
      assert.ok(
        (await phonePage.eval(() => document.querySelectorAll('[data-hand-card]').length)) >= 2,
        'Phone Hand sheet missing investigator cards',
      );
      await assertZeroHorizontalOverflow(phonePage, 'Phone Hand Sheet 390x844');
      await phonePage.clickSelector('[data-sheet="hand"] button[aria-label="Close"]');
      await phonePage.waitFor(() => !document.querySelector('[data-sheet="hand"]'), {
        label: 'Phone Hand sheet dismissed',
      });

      // Test Expandable Team & Seals Bottom Sheet
      await phonePage.clickSelector('[data-sheet-tab="team"]');
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-sheet="team"]')), {
        label: 'Phone Team & Seals bottom sheet',
      });
      assert.equal(
        await phonePage.eval(() => document.querySelectorAll('[data-sheet="team"] [data-seal]').length),
        4,
        'Phone Team sheet missing 4-town Seal strip',
      );
      assert.equal(
        await phonePage.eval(() => document.querySelectorAll('[data-sheet="team"] [data-roster]').length),
        4,
        'Phone Team sheet missing 4 investigators',
      );
      await sleep(350);
      await assertZeroHorizontalOverflow(phonePage, 'Phone Team Sheet 390x844');
      const teamSheetShot = await maybeCapture(phonePage, 'e2e_pass6_phone_390_team_sheet.png');
      if (teamSheetShot) summary.screenshots.phone390TeamSheet = teamSheetShot;
      await phonePage.clickSelector('[data-sheet="team"] button[aria-label="Close"]');
      await phonePage.waitFor(() => !document.querySelector('[data-sheet="team"]'), {
        label: 'Phone Team sheet dismissed',
      });

      // Pass 9: Phone MenuSheet Table Preferences (Fun Animations, Wake Lock, Haptics, Volume)
      await phonePage.clickSelector('[data-open-menu]');
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-sheet="menu"] [data-table-preferences]')), {
        label: 'Phone MenuSheet Table Preferences',
      });
      await sleep(260);
      assert.ok(
        await phonePage.eval(
          () =>
            Boolean(document.querySelector('[data-sheet="menu"] [data-fun-animations]')) &&
            Boolean(document.querySelector('[data-sheet="menu"] [data-wake-lock]')) &&
            Boolean(document.querySelector('[data-sheet="menu"] [data-haptics-toggle]')) &&
            Boolean(document.querySelector('[data-sheet="menu"] [data-sound-volume]')),
        ),
        'Phone MenuSheet missing Pass 9 Table Preferences controls',
      );
      await assertZeroHorizontalOverflow(phonePage, 'Phone MenuSheet Table Preferences 390x844');
      await phonePage.clickSelector('[data-sheet="menu"] button[aria-label="Close"]');
      await phonePage.waitFor(() => !document.querySelector('[data-sheet="menu"]'), {
        label: 'Phone MenuSheet dismissed',
      });
      summary.phonePortraitVerified = true;

      // Rotate to 844x390 Landscape Phone and verify 0px horizontal overflow + right-hand 3x3 thumb dock
      await phonePage.setViewport(844, 390);
      await sleep(300);
      await phonePage.waitFor(() => Boolean(document.querySelector('[data-phone-dock]')), {
        label: 'Landscape phone dock at 844x390',
      });
      await assertZeroOverflow(phonePage, 'Phone Landscape Tabletop 844x390');
      summary.viewportsChecked.push('PhoneLandscape@844x390');
      const landscapeShot = await maybeCapture(phonePage, 'e2e_pass6_phone_844_landscape.png');
      if (landscapeShot) summary.screenshots.phone844Landscape = landscapeShot;
      summary.phoneLandscapeVerified = true;

      await assertZeroErrors(phonePage, 'Phone 390x844 & 844x390 suite');
      console.log(
        `[5/8] Automatic Phone UI verified (390x844 0px shift ${phoneRectGuide.top}/${phoneRectGuide.height}, zoom/fit, Hand/Team/Menu Preferences sheets, 844x390 landscape, 0 errors).`,
      );
    } finally {
      await phonePage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 3.5: Pass 9 Low-Poly Combat VFX, Callout Suppression, Auto-Unmount,
    //           Unhandled Rejection Toast & ErrorBoundary Recovery
    // -----------------------------------------------------------------------
    const pass9Page = await browser.newPage({ width: 1280, height: 720 });
    try {
      await pass9Page.goto(server.url);
      await unlockWardOnPage(pass9Page, WARD_PASS);

      // 1) Frozen low-poly Shoggoth Down slash + stamp at 1280x720 with 0px map shift
      await pass9Page.goto(`${server.url}/?view=tabletop&fixture=midgame_crisis&callout=shoggoth_down&freeze=1&clean=1`);
      await pass9Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-fun-vfx="shoggoth_down"]')) &&
          Boolean(document.querySelector('[data-fun-callout="shoggoth_down"]')),
        { timeoutMs: 8000, label: 'Pass 9 frozen SHOGGOTH DOWN VFX & callout stamp' },
      );
      await sleep(220);
      const vfxRect1280 = await getBoardMapRect(pass9Page);
      assertZeroMapShift(summary.mapRects['desktop_1280x720'], vfxRect1280, 'Desktop 1280x720 SHOGGOTH DOWN VFX');
      await assertZeroOverflow(pass9Page, 'Desktop 1280x720 SHOGGOTH DOWN VFX');
      const vfxDeskShot = await maybeCapture(pass9Page, 'e2e_pass9_shoggoth_vfx_1280.png');
      if (vfxDeskShot) summary.screenshots.pass9ShoggothVfx1280 = vfxDeskShot;

      // 2) Toggling Fun Animations OFF suppresses active VFX & callout immediately with 0px map shift
      await pass9Page.clickSelector('[data-session]');
      await pass9Page.waitFor(() => Boolean(document.querySelector('[data-fun-animations]')), {
        label: 'Fun Animations toggle in SessionMenu',
      });
      await pass9Page.clickSelector('[data-fun-animations]');
      await pass9Page.waitFor(
        () => !document.querySelector('[data-fun-vfx]') && !document.querySelector('[data-fun-callout]'),
        { timeoutMs: 3000, label: 'VFX & callout suppressed when Fun Animations toggled OFF' },
      );
      assertZeroMapShift(summary.mapRects['desktop_1280x720'], await getBoardMapRect(pass9Page), 'Desktop 1280x720 VFX suppressed');
      // Toggle back ON for auto-unmount & Phone callout checks
      await pass9Page.clickSelector('[data-fun-animations]');
      await pass9Page.clickSelector('[data-session]');

      // 3) Unfrozen low-poly Cultist slash mounts and cleanly auto-unmounts leaving 0 idle VFX
      await pass9Page.goto(`${server.url}/?view=tabletop&fixture=midgame_crisis&callout=cultist&clean=1`);
      await pass9Page.waitFor(() => Boolean(document.querySelector('[data-fun-vfx="cultist"]')), {
        timeoutMs: 5000,
        label: 'Unfrozen Cultist slash burst mount',
      });
      await pass9Page.waitFor(() => !document.querySelector('[data-fun-vfx]'), {
        timeoutMs: 4000,
        label: 'Cultist slash burst auto-unmount (0 idle animations)',
      });

      // 4) Unhandled rejection toast renders and dismisses cleanly with 0 console/page errors
      await pass9Page.eval(() => {
        window.dispatchEvent(
          new PromiseRejectionEvent('unhandledrejection', {
            promise: Promise.resolve(),
            reason: new Error('Background sync retry notice'),
          }),
        );
      });
      await pass9Page.waitFor(() => Boolean(document.querySelector('[data-rejection-toast]')), {
        timeoutMs: 4000,
        label: 'Global unhandledrejection toast',
      });
      await pass9Page.clickSelector('[data-rejection-toast] button');
      await pass9Page.waitFor(() => !document.querySelector('[data-rejection-toast]'), {
        timeoutMs: 3000,
        label: 'Global unhandledrejection toast dismissed',
      });

      // 5) Phone 390x844 OH @#$%! Eldritch Eye burst + Presence/Sync Toasts with 0px shift & 0px overflow
      await pass9Page.setViewport(390, 844);
      await pass9Page.goto(
        `${server.url}/?view=tabletop&fixture=midgame_crisis&callout=old_one&freeze=1&notice=1&clean=1`,
      );
      await pass9Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-fun-vfx="old_one"]')) &&
          Boolean(document.querySelector('[data-fun-callout="old_one"]')) &&
          document.querySelectorAll('[data-notice]').length >= 1,
        { timeoutMs: 8000, label: 'Phone 390x844 OH @#$%! VFX & Presence Toasts' },
      );
      await sleep(240);
      assertZeroMapShift(summary.mapRects['phone_390x844'], await getBoardMapRect(pass9Page), 'Phone 390x844 Old One VFX + Notices');
      await assertZeroOverflow(pass9Page, 'Phone 390x844 Old One VFX + Notices');
      const vfxPhoneShot = await maybeCapture(pass9Page, 'e2e_pass9_phone_vfx_notices_390.png');
      if (vfxPhoneShot) summary.screenshots.pass9PhoneVfxNotices390 = vfxPhoneShot;

      await assertZeroErrors(pass9Page, 'Pass 9 VFX, Toggle Suppression, Auto-Unmount & Rejection Toast');
      summary.pass9PreferencesAndCalloutsVerified = true;
    } finally {
      await pass9Page.close();
    }

    // ErrorBoundary ("The Chart Has Torn") verified in an isolated tab (expects the intentional ?crash=1 throw)
    const crashPage = await browser.newPage({ width: 1280, height: 720 });
    try {
      await crashPage.goto(server.url);
      await unlockWardOnPage(crashPage, WARD_PASS);
      await crashPage.goto(`${server.url}/?view=tabletop&crash=1&clean=1`);
      await crashPage.waitFor(() => Boolean(document.querySelector('[data-error-boundary]')), {
        timeoutMs: 8000,
        label: 'ErrorBoundary fallback (The Chart Has Torn)',
      });
      const errText = await crashPage.eval(() => ({
        title: document.querySelector('#torn-title')?.textContent ?? '',
        message: document.querySelector('[data-error-message]')?.textContent ?? '',
        hasReload: Boolean(document.querySelector('[data-reload-table]')),
        hasExport: Boolean(document.querySelector('[data-export-last-save]')),
        hasCopy: Boolean(document.querySelector('[data-copy-error]')),
      }));
      assert.match(errText.title, /The Chart Has Torn/i);
      assert.match(errText.message, /\?crash=1/i);
      assert.equal(errText.hasReload && errText.hasExport && errText.hasCopy, true);
      await assertZeroOverflow(crashPage, 'ErrorBoundary Desktop 1280x720');
      const ebShot = await maybeCapture(crashPage, 'e2e_pass9_error_boundary_1280.png');
      if (ebShot) summary.screenshots.pass9ErrorBoundary1280 = ebShot;
      await crashPage.setViewport(390, 844);
      await sleep(150);
      await assertZeroHorizontalOverflow(crashPage, 'ErrorBoundary Phone 390x844');
      summary.pass9ErrorBoundaryVerified = true;
      console.log(
        '[5.5/8] Pass 9 Low-Poly VFX (ON/OFF suppression + auto-unmount), Rejection Toast & ErrorBoundary verified (0px map shift, 0 errors).',
      );
    } finally {
      await crashPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 3.6: Pass 10 Lazy AI Strategy Coach, Watch All-Bot Match,
    //           Coastal Destruction Cinema & On-Map Spawn Cause Pills
    // -----------------------------------------------------------------------
    const pass10Page = await browser.newPage({ width: 1280, height: 720 });
    try {
      await pass10Page.goto(server.url);
      await unlockWardOnPage(pass10Page, WARD_PASS);
      await pass10Page.waitFor(() => Boolean(document.querySelector('[data-party="4"]')), {
        label: 'Pass 10 Lobby ready',
      });
      await pass10Page.clickSelector('[data-mode="solo"]');
      await pass10Page.clickSelector('[data-party="4"]');
      await pass10Page.clickButtonByText('Launch Expedition');
      await pass10Page.waitFor(
        () => Boolean(document.querySelector('svg[aria-label*="Maine coast"]')),
        { timeoutMs: 8000, label: 'Pass 10 Solo Tabletop mounted' },
      );
      await pass10Page.eval(() => {
        const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
        if (skip) skip.click();
      });
      await pass10Page.waitFor(
        () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        { timeoutMs: 8000, label: 'Pass 10 Solo Walk ready' },
      );

      // 1) Assert 0 KB of AI weights / ai-*.js fetched while Coach & Bots are OFF
      const preCoachAiReqs = pass10Page
        .getNetworkRequests()
        .filter((u) => /coach_weights\.bin|coach_manifest\.json|\/assets\/ai-/i.test(u));
      assert.deepEqual(preCoachAiReqs, [], `Expected 0 AI fetches while OFF, got: ${preCoachAiReqs.join(', ')}`);
      const coachBaseRect1280 = await getBoardMapRect(pass10Page);

      // 2) Toggle AI Strategy Coach ON -> loads real public/ai/coach_weights.bin -> shows Win Prob % & Neural suggestions
      await pass10Page.clickSelector('[data-session]');
      await pass10Page.waitFor(() => Boolean(document.querySelector('[data-ai-coach-toggle]')), {
        label: 'SessionMenu AI Strategy Coach toggle',
      });
      await pass10Page.clickSelector('[data-ai-coach-toggle]');
      await pass10Page.clickSelector('[data-session]');

      await pass10Page.waitFor(
        () => {
          const wp = document.querySelector('[data-coach-winprob]')?.textContent ?? '';
          return /Win Prob:\s*\d+%/.test(wp) && Boolean(document.querySelector('[data-coach-apply]'));
        },
        { timeoutMs: 12000, label: 'AI Coach neural inference ready with Win Prob % & Apply button' },
      );
      const postCoachAiReqs = pass10Page.getNetworkRequests();
      assert.ok(
        postCoachAiReqs.some((u) => /coach_weights\.bin/i.test(u)),
        'Expected coach_weights.bin to be fetched when AI Coach toggled ON',
      );
      assert.ok(
        postCoachAiReqs.some((u) => /coach_manifest\.json/i.test(u)),
        'Expected coach_manifest.json to be fetched when AI Coach toggled ON',
      );

      await pass10Page.clickSelector('[data-coach-expand]');
      await pass10Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-coach-popover]')) &&
          document.querySelector('[data-coach-source]')?.getAttribute('data-coach-source') === 'neural' &&
          document.querySelectorAll('[data-coach-suggestion]').length >= 1,
        { timeoutMs: 5000, label: 'AI Coach popover shows Neural AI source & ranked suggestions' },
      );
      await sleep(220);
      assertZeroMapShift(coachBaseRect1280, await getBoardMapRect(pass10Page), 'Desktop 1280x720 AI Coach Pill + Popover');
      await assertZeroOverflow(pass10Page, 'Desktop 1280x720 AI Coach Pill + Popover');
      const coachShot = await maybeCapture(pass10Page, 'e2e_pass10_ai_coach_1280.png');
      if (coachShot) summary.screenshots.pass10AiCoach1280 = coachShot;

      // 3) Click 1-tap Apply -> verify legal move executes (actions logged increments!)
      const actionsBeforeApply = await pass10Page.eval(() => {
        const undo = document.querySelector('[data-undo]')?.getAttribute('aria-disabled');
        const txt = document.body.textContent ?? '';
        const m = /(\d+)\/4/.exec(txt);
        return { undo, actionsText: m?.[0] ?? '' };
      });
      await pass10Page.clickSelector('[data-coach-apply]');
      await pass10Page.waitFor(
        (prev) => {
          const theater = Boolean(document.querySelector('[aria-label="Event Theater"]'));
          const undo = document.querySelector('[data-undo]')?.getAttribute('aria-disabled');
          const txt = document.body.textContent ?? '';
          const m = /(\d+)\/4/.exec(txt);
          return theater || undo !== prev.undo || (m?.[0] ?? '') !== prev.actionsText;
        },
        { args: [actionsBeforeApply], timeoutMs: 8000, label: 'AI Coach 1-tap Apply executes real legal action' },
      );
      // Turn Coach back OFF cleanly so subsequent Lobby tests start with clean default
      await pass10Page.clickSelector('[data-session]');
      await pass10Page.clickSelector('[data-ai-coach-toggle]');
      await pass10Page.clickSelector('[data-session]');
      summary.pass10LazyAiCoachVerified = true;

      // 4) On-Map Floating Spawn Cause Pill (Desktop 1280x720 & Phone 390x844)
      await pass10Page.goto(`${server.url}/?view=tabletop&fixture=midgame_crisis&spawn=ambush&clean=1`);
      await pass10Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-spawn-cause="ambush"]')) &&
          Boolean(document.querySelector('[data-event-cause-pill="ambush"]')),
        { timeoutMs: 8000, label: 'Desktop 1280x720 On-Map Ambush Spawn Cause Pill' },
      );
      await sleep(220);
      assertZeroMapShift(summary.mapRects['desktop_1280x720'], await getBoardMapRect(pass10Page), 'Desktop 1280x720 Spawn Cause Pill');
      await assertZeroOverflow(pass10Page, 'Desktop 1280x720 Spawn Cause Pill');
      const spawnShot = await maybeCapture(pass10Page, 'e2e_pass10_spawn_cause_1280.png');
      if (spawnShot) summary.screenshots.pass10SpawnCause1280 = spawnShot;

      // 5) Coastal Destruction Defeat Cinema (Desktop 1280x720 & Phone 390x844) + Fun Animations OFF suppression
      await pass10Page.goto(`${server.url}/?view=tabletop&fixture=defeat&cinema=defeat&freeze=1&clean=1`);
      await pass10Page.waitFor(
        () => Boolean(document.querySelector('[data-cinema="defeat"]')) && Boolean(document.querySelector('[data-cinema-skip]')),
        { timeoutMs: 8000, label: 'Desktop 1280x720 Coastal Destruction Defeat Cinema' },
      );
      await sleep(220);
      await assertZeroOverflow(pass10Page, 'Desktop 1280x720 Coastal Destruction Defeat Cinema');
      const defeatCinemaShot = await maybeCapture(pass10Page, 'e2e_pass10_defeat_cinema_1280.png');
      if (defeatCinemaShot) summary.screenshots.pass10DefeatCinema1280 = defeatCinemaShot;

      // Phone 390x844 check for Spawn Cause Pill + Defeat Cinema + AI Coach Pill
      await pass10Page.setViewport(390, 844);
      await pass10Page.goto(`${server.url}/?view=tabletop&fixture=midgame_crisis&spawn=ambush&coach=1&clean=1`);
      await pass10Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-spawn-cause="ambush"]')) &&
          Boolean(document.querySelector('[data-coach-pill="portrait"]')),
        { timeoutMs: 12000, label: 'Phone 390x844 Spawn Cause Pill + Coach Pill' },
      );
      await sleep(240);
      assertZeroMapShift(summary.mapRects['phone_390x844'], await getBoardMapRect(pass10Page), 'Phone 390x844 Spawn Cause + Coach Pill');
      await assertZeroOverflow(pass10Page, 'Phone 390x844 Spawn Cause + Coach Pill');

      await pass10Page.goto(`${server.url}/?view=tabletop&fixture=defeat&cinema=defeat&freeze=1&clean=1`);
      await pass10Page.waitFor(() => Boolean(document.querySelector('[data-cinema="defeat"]')), {
        timeoutMs: 8000,
        label: 'Phone 390x844 Coastal Destruction Defeat Cinema',
      });
      await assertZeroOverflow(pass10Page, 'Phone 390x844 Coastal Destruction Defeat Cinema');
      summary.pass10SpawnCausePillVerified = true;
      summary.pass10EndGameCinemaVerified = true;

      // 6) Watch All-Bot Match (Desktop 1280x720): Bots automatically advance legal moves using real coach_weights.bin!
      await pass10Page.setViewport(1280, 720);
      await pass10Page.goto(server.url);
      await pass10Page.waitFor(() => Boolean(document.querySelector('[data-watch-bots]')), {
        label: 'Lobby Watch Bots button',
      });
      await pass10Page.clickSelector('[data-watch-bots]');
      await pass10Page.waitFor(
        () =>
          Boolean(document.querySelector('[data-spectator-lens]')) &&
          document.querySelectorAll('[data-bot-badge]').length >= 2,
        { timeoutMs: 12000, label: 'Watch Bots live tabletop with Spectator Lens & Bot badges' },
      );
      // Set playback speed to Fast so Bots visibly execute real turns quickly
      await pass10Page.eval(() => {
        const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
        if (skip) skip.click();
      });
      await pass10Page.waitFor(
        () => {
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) skip.click();
          const body = document.body.textContent ?? '';
          // Either a Bot spent an action (actions remaining < 4 or turn >= 2) OR Event Theater played a Bot action
          return /Turn\s+[2-9]|([0-3])\/4\b/i.test(body);
        },
        { timeoutMs: 15000, intervalMs: 250, label: 'All-Bot Spectate bots autonomously executing legal actions' },
      );
      assertZeroMapShift(summary.mapRects['desktop_1280x720'], await getBoardMapRect(pass10Page), 'Desktop 1280x720 Watch Bots');
      await assertZeroOverflow(pass10Page, 'Desktop 1280x720 Watch Bots');
      const watchBotsShot = await maybeCapture(pass10Page, 'e2e_pass10_watch_bots_1280.png');
      if (watchBotsShot) summary.screenshots.pass10WatchBots1280 = watchBotsShot;
      summary.pass10WatchBotsVerified = true;

      await assertZeroErrors(pass10Page, 'Pass 10 AI Coach, Watch Bots, Coastal Cinema & Spawn Cause Pill');
      console.log(
        '[6/8] Pass 10 Lazy AI Coach (0-KB OFF -> Neural ON -> Apply), Watch Bots, Coastal Destruction Cinema & Spawn Cause Pills verified (0px map shift, 0 errors).',
      );
    } finally {
      await pass10Page.close();
    }

    // -----------------------------------------------------------------------
    // TEST 4: Live 4-Tab WebRTC — Friend Host (Sarah) + Phone Guest (Logan)
    //         + Lobby Desktop Spectator (Maya) + Mid-Game Phone Spectator (Devon)
    // -----------------------------------------------------------------------
    if (!SKIP_WEBRTC) {
      const hostPage = await browser.newPage({ width: 1440, height: 900 });
      const guestPhone = await browser.newPage({ width: 390, height: 844 });
      const lobbySpectator = await browser.newPage({ width: 1280, height: 720 });
      const latePhoneSpectator = await browser.newPage({ width: 390, height: 844 });
      try {
        // Tab 1: Arbitrary friend "Sarah" (Desktop, zero account, zero PAT) hosts a new table!
        await hostPage.goto(server.url);
        await unlockWardOnPage(hostPage, WARD_PASS);
        await hostPage.clickSelector('[data-mode="online"]');
        await hostPage.waitFor(() => Boolean(document.querySelector('[data-nickname]')), {
          label: 'Host nickname input',
        });
        await hostPage.fill('[data-nickname]', 'Sarah');
        await hostPage.clickSelector('[data-host-table]');

        const hostOpenStart = Date.now();
        const roomCode = await hostPage.waitFor(
          () => {
            const codeEl = document.querySelector('[data-room-code]');
            const statusText = [...document.querySelectorAll('[role="status"]')].map((el) => el.textContent ?? '').join(' ');
            if (!codeEl || !/Connected/i.test(statusText)) return null;
            return (codeEl.textContent ?? '').trim();
          },
          { timeoutMs: 25000, label: 'Sarah PeerJS room open & connected' },
        );
        const hostOpenMs = Date.now() - hostOpenStart;

        // Verify Pass 7 Copy Watch Link button is shown on Host Lobby
        assert.equal(
          await hostPage.eval(() => Boolean(document.querySelector('[data-copy-watch]'))),
          true,
          'Host Lobby missing Copy Watch Link button',
        );

        // Tab 2: Phone Guest ("Logan", 390x844) opens ?room=<CODE>, unlocks, auto-joins as Player!
        await guestPhone.goto(`${server.url}/?room=${encodeURIComponent(roomCode)}`);
        const guestInvite = await guestPhone.waitFor(
          () => document.querySelector('[role="status"]')?.textContent ?? null,
          { label: 'Phone Guest Ward Gate invite banner' },
        );
        assert.match(guestInvite, new RegExp(roomCode));
        await assertZeroHorizontalOverflow(guestPhone, 'Phone Guest Ward Gate 390x844');

        const connectStart = Date.now();
        await unlockWardOnPage(guestPhone, WARD_PASS);

        await hostPage.waitFor(
          () => /Waiting on|All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Sarah sees Phone Guest joined WebRTC room' },
        );
        await guestPhone.waitFor(
          () => Boolean(document.querySelector('[data-room-code]')) && /Not ready|Ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Phone Guest WebRTC connected in lobby' },
        );
        const webrtcConnectMs = Date.now() - connectStart;

        // Update Phone Guest nickname to "Logan"
        await guestPhone.fill('input[aria-label="Your name"]', 'Logan');
        await guestPhone.eval(() => {
          const inp = document.querySelector('input[aria-label="Your name"]');
          if (inp instanceof HTMLElement) inp.blur();
        });
        await hostPage.waitFor(
          () => (document.body.textContent ?? '').includes('Logan'),
          { timeoutMs: 10000, label: 'Sarah sees Logan nickname synced' },
        );

        // Tab 3: Lobby Desktop Spectator ("Maya", 1280x720) opens ?room=<CODE>&watch=1 -> auto-joins as Spectator!
        await lobbySpectator.goto(`${server.url}/?room=${encodeURIComponent(roomCode)}&watch=1`);
        await unlockWardOnPage(lobbySpectator, WARD_PASS);
        await lobbySpectator.waitFor(
          () => document.querySelector('[data-role-toggle]')?.getAttribute('data-role-toggle') === 'spectator',
          { timeoutMs: 25000, label: 'Lobby Spectator auto-joined as spectator via ?watch=1' },
        );
        await hostPage.waitFor(
          () => document.querySelector('[data-spectators]')?.getAttribute('data-spectators') === '1',
          { timeoutMs: 12000, label: 'Sarah Lobby shows 1 spectator' },
        );
        await assertZeroOverflow(lobbySpectator, 'Lobby Desktop Spectator 1280x720');

        // Verify Phone Guest sees host-controlled Safe Undo read-only badge & 0px horizontal overflow
        const guestUndoBadge = await guestPhone.eval(
          () => document.querySelector('[data-safe-undo]')?.textContent ?? '',
        );
        assert.match(guestUndoBadge, /Safe Undo: On/i);
        await assertZeroHorizontalOverflow(guestPhone, 'Phone Guest Online Lobby 390x844');

        // Sarah picks investigator, Logan (on Phone) picks physician and clicks Ready (spectator Maya never blocks!)
        await hostPage.clickSelector('[data-choose="investigator"]');
        await guestPhone.clickSelector('[data-choose="physician"]');
        await guestPhone.clickButtonByText('Not ready');

        await hostPage.waitFor(
          () => /All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 12000, label: 'Sarah sees Logan ready' },
        );

        // Sarah launches Expedition -> Host, Phone Guest, AND Lobby Spectator all enter Tabletop!
        const launchStart = Date.now();
        await hostPage.clickButtonByText('Launch Expedition');
        await hostPage.waitFor(
          () => Boolean(document.querySelector('svg[aria-label*="Maine coast"]')),
          { timeoutMs: 12000, label: 'Sarah Desktop tabletop mounted' },
        );
        await guestPhone.waitFor(
          () => Boolean(document.querySelector('[data-phone-dock]')),
          { timeoutMs: 12000, label: 'Logan Phone tabletop synced from Sarah' },
        );
        await lobbySpectator.waitFor(
          () => Boolean(document.querySelector('[data-spectator-lens]')),
          { timeoutMs: 12000, label: 'Lobby Spectator Lens mounted on launch' },
        );
        const launchSyncMs = Date.now() - launchStart;
        await assertZeroOverflow(guestPhone, 'Phone Guest Tabletop 390x844');
        await assertZeroOverflow(lobbySpectator, 'Desktop Spectator Tabletop 1280x720');
        summary.viewportsChecked.push('PhoneGuestWebRTC@390x844', 'DesktopSpectator@1280x720');

        // Verify Spectator Lens is strictly read-only (zero player command buttons) and has 0px map shift!
        const specTheaterRect = await getBoardMapRect(lobbySpectator);
        for (const p of [hostPage, guestPhone, lobbySpectator]) {
          await p.eval(() => {
            const skip =
              document.querySelector('[data-skip]') ??
              [...document.querySelectorAll('button')].find((b) =>
                /Skip All/i.test(`${b.textContent ?? ''} ${b.getAttribute('aria-label') ?? ''}`),
              );
            if (skip instanceof HTMLElement) skip.click();
          });
        }
        await hostPage.waitFor(
          () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
          { timeoutMs: 10000, label: 'Sarah Walk button unlocked' },
        );
        await guestPhone.waitFor(
          () => Boolean(document.querySelector('[data-stage="guide"]')),
          { timeoutMs: 10000, label: 'Phone Guest setup theater cleared' },
        );
        await lobbySpectator.waitFor(
          () => Boolean(document.querySelector('[data-stage="guide"]')),
          { timeoutMs: 10000, label: 'Desktop Spectator setup theater cleared' },
        );

        const guestPhoneBaseRect = await getBoardMapRect(guestPhone);
        const specGuideRect = await getBoardMapRect(lobbySpectator);
        assertZeroMapShift(specTheaterRect, specGuideRect, 'Desktop Spectator 1280x720 Theater vs Guide');
        summary.mapRects['spectator_1280x720'] = specGuideRect;

        // Verify Spectator cannot see Walk/End Actions and can switch inspected hands cleanly!
        assert.equal(
          await lobbySpectator.eval(() =>
            [...document.querySelectorAll('button')].some((b) => /^(Walk|End Actions)$/i.test((b.textContent ?? '').trim())),
          ),
          false,
          'Desktop Spectator should not render player action buttons',
        );
        await lobbySpectator.clickSelector('[data-watch="physician"]');
        await lobbySpectator.waitFor(
          () => document.querySelector('[data-spectator-lens]')?.getAttribute('data-spectator-lens') === 'physician',
          { timeoutMs: 5000, label: 'Desktop Spectator Lens switched to Physician hand' },
        );

        // Collaborative WebRTC Map Ping (Player -> Phone Guest & Spectator, AND Spectator -> Host & Phone Guest!)
        const pingStart = Date.now();
        await hostPage.eval(() => {
          const node = document.querySelector('[data-node="portland_head_light"]');
          if (!node) throw new Error('portland_head_light node missing');
          node.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 }));
        });
        await guestPhone.waitFor(
          () => Boolean(document.querySelector('[data-ping="portland_head_light"]')),
          { timeoutMs: 8000, label: 'Phone Guest receives WebRTC Map Ping ripple' },
        );
        const pingSyncMs = Date.now() - pingStart;
        summary.webrtcMapPingVerified = true;

        // Spectator sends brass eye-crest Map Ping on cedar_chapel -> Sarah & Logan both receive [data-ping-spectator]!
        const specPingStart = Date.now();
        await lobbySpectator.eval(() => {
          const node = document.querySelector('[data-node="cedar_chapel"]');
          if (!node) throw new Error('cedar_chapel node missing');
          node.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 }));
        });
        await hostPage.waitFor(
          () => Boolean(document.querySelector('[data-ping="cedar_chapel"][data-ping-spectator]')),
          { timeoutMs: 8000, label: 'Host receives Spectator brass eye-crest Map Ping' },
        );
        await guestPhone.waitFor(
          () => Boolean(document.querySelector('[data-ping="cedar_chapel"][data-ping-spectator]')),
          { timeoutMs: 8000, label: 'Phone Guest receives Spectator brass eye-crest Map Ping' },
        );
        const spectatorPingSyncMs = Date.now() - specPingStart;
        summary.spectatorPingVerified = true;

        // Verify Phone Guest CANNOT act on Sarah's turn
        const guestHasWalkOnTurn1 = await guestPhone.eval(() =>
          Boolean(document.querySelector('[data-action="walk"]')),
        );
        assert.equal(guestHasWalkOnTurn1, false, 'Phone Guest should not have Walk button during Sarah turn!');

        // Sarah Walks -> Phone Guest & Desktop Spectator receive synced move + Event Theater with 0px map shift!
        await hostPage.clickButtonByText('Walk');
        const hostWalkTarget = await hostPage.waitFor(
          () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
          { label: 'Sarah reachable walk node' },
        );
        const moveSyncStart = Date.now();
        await hostPage.clickSelector(`[data-node="${hostWalkTarget}"]`);

        const guestSawSync = await guestPhone.waitFor(
          (targetLoc) => {
            const theater = Boolean(document.querySelector('[aria-label="Event Theater"]'));
            const movedPawn = Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`));
            return theater || movedPawn ? { theater, movedPawn } : null;
          },
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Phone Guest receives Sarah move sync' },
        );
        const hostToGuestSyncMs = Date.now() - moveSyncStart;
        assertZeroMapShift(guestPhoneBaseRect, await getBoardMapRect(guestPhone), 'Phone Guest 390x844 Synced Event Theater');

        await guestPhone.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`)),
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Phone Guest pawn synced' },
        );
        await lobbySpectator.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`)),
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Desktop Spectator pawn synced' },
        );
        assertZeroMapShift(specGuideRect, await getBoardMapRect(lobbySpectator), 'Desktop Spectator Synced Move');

        // Tab 4: Mid-Game Late-Join Phone Spectator ("Devon", 390x844) joins AFTER game launched & Sarah moved!
        const lateJoinStart = Date.now();
        await latePhoneSpectator.goto(`${server.url}/?room=${encodeURIComponent(roomCode)}&watch=1`);
        await unlockWardOnPage(latePhoneSpectator, WARD_PASS);
        await latePhoneSpectator.waitFor(
          (targetLoc) =>
            Boolean(document.querySelector('[data-phone-dock]')) &&
            Boolean(document.querySelector('[data-spectator-lens]')) &&
            Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`)),
          { args: [hostWalkTarget], timeoutMs: 25000, label: 'Mid-Game Phone Spectator late-join synced live board' },
        );
        const lateJoinSyncMs = Date.now() - lateJoinStart;

        // Verify ALL tabs now show 2 spectators watching, zero action buttons on Phone Spectator, and 0px overflow!
        await hostPage.waitFor(
          () => document.querySelector('[data-watchers]')?.getAttribute('data-watchers') === '2',
          { timeoutMs: 10000, label: 'Host shows 2 watching' },
        );
        // Pass 9: Verify live WebRTC Presence Toast renders on Host when mid-game spectator joins, with 0px map shift!
        const hostBaseRectBeforeNotice = await getBoardMapRect(hostPage);
        await hostPage.waitFor(
          () =>
            [...document.querySelectorAll('[data-notice]')].some((el) =>
              /watching|joined|stepped away|claimed/i.test(el.textContent ?? ''),
            ),
          { timeoutMs: 8000, label: 'Host displays live WebRTC Presence Toast on spectator join' },
        );
        assertZeroMapShift(
          hostBaseRectBeforeNotice,
          await getBoardMapRect(hostPage),
          'Host Desktop 1440x900 Live WebRTC Presence Toast',
        );
        summary.pass9PresenceToastsVerified = true;
        await latePhoneSpectator.waitFor(
          () => document.querySelector('[data-watchers]')?.getAttribute('data-watchers') === '2',
          { timeoutMs: 10000, label: 'Phone Late Spectator shows 2 watching' },
        );
        assert.equal(
          await latePhoneSpectator.eval(() => Boolean(document.querySelector('[data-action="walk"]'))),
          false,
          'Phone Late Spectator should not have player Walk action',
        );
        await assertZeroOverflow(latePhoneSpectator, 'Phone Late Spectator 390x844');
        summary.viewportsChecked.push('PhoneLateSpectator@390x844');
        const latePhoneBaseRect = await getBoardMapRect(latePhoneSpectator);
        summary.mapRects['phone_spectator_390x844'] = latePhoneBaseRect;
        summary.unlimitedSpectatorsVerified = true;
        summary.lateJoinPhoneSpectatorVerified = true;

        // Trigger fresh spectator ping before capturing Spectator screenshots!
        await lobbySpectator.eval(() => {
          const node = document.querySelector('[data-node="cedar_chapel"]');
          if (node) node.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 }));
        });
        await sleep(200);
        const deskSpecShot = await maybeCapture(lobbySpectator, 'e2e_pass7_desktop_spectator_1280.png');
        if (deskSpecShot) summary.screenshots.desktopSpectator1280 = deskSpecShot;
        const phoneLateShot = await maybeCapture(latePhoneSpectator, 'e2e_pass7_phone_late_spectator_390.png');
        if (phoneLateShot) summary.screenshots.phoneLateSpectator390 = phoneLateShot;

        // Sarah finishes Turn 1 -> Turn 2 begins on Phone Guest (Logan)!
        let reachedGuestTurn2 = false;
        for (let step = 0; step < 50; step += 1) {
          const isTurn2 = await guestPhone.eval(() => {
            const walk = document.querySelector('[data-action="walk"]');
            return Boolean(walk && walk.getAttribute('aria-disabled') !== 'true');
          });
          if (isTurn2) {
            reachedGuestTurn2 = true;
            break;
          }

          for (const p of [hostPage, guestPhone, lobbySpectator, latePhoneSpectator]) {
            await p.eval(() => {
              const skip =
                document.querySelector('[data-skip]') ??
                [...document.querySelectorAll('button')].find((b) =>
                  /Skip All/i.test(`${b.textContent ?? ''} ${b.getAttribute('aria-label') ?? ''}`),
                );
              if (skip instanceof HTMLElement) skip.click();
            });
          }

          await hostPage.eval(() => {
            const guardConfirm = document.querySelector('[data-guard-confirm]');
            if (guardConfirm instanceof HTMLElement) {
              guardConfirm.click();
              return;
            }
            const phaseBtn = document.querySelector('[data-phase-command]');
            if (phaseBtn && !phaseBtn.hasAttribute('disabled')) {
              phaseBtn.click();
              return;
            }
            const endBtn = [...document.querySelectorAll('[role="toolbar"] button')].find(
              (b) => /End Actions/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true',
            );
            if (endBtn) endBtn.click();
          });

          await resolveAnyPendingPrompt(hostPage);
          await resolveAnyPendingPrompt(guestPhone);
          await sleep(160);
        }
        assert.equal(reachedGuestTurn2, true, 'Phone Guest (Logan) did not reach Turn 2 Walk control');

        // Verify Phone Guest tab title has [Your Turn] and Desktop Host (Sarah) is locked out-of-turn!
        const guestTitle = await guestPhone.eval(() => document.title);
        assert.match(guestTitle, /\[Your Turn\]/i);
        assert.equal(
          await hostPage.eval(() =>
            [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
          ),
          false,
          'Desktop Host (Sarah) should be locked out-of-turn on Turn 2',
        );

        // Phone Guest (Logan) taps Walk + taps one-thumb destination pill `[data-destination]`!
        await guestPhone.clickSelector('[data-action="walk"]');
        const phoneDest = await guestPhone.waitFor(
          () => document.querySelector('[data-destination]')?.getAttribute('data-destination') ?? null,
          { label: 'Phone one-thumb Walk destination pill' },
        );
        const guestMoveStart = Date.now();
        await guestPhone.clickSelector(`[data-destination="${phoneDest}"]`);
        await hostPage.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:physician"]`)),
          { args: [phoneDest], timeoutMs: 12000, label: 'Sarah Desktop receives Logan Phone Turn 2 move' },
        );
        const guestToHostSyncMs = Date.now() - guestMoveStart;

        // Verify BOTH Spectators also received Logan's Turn 2 move with 0px map shift on Phone Late Spectator!
        await latePhoneSpectator.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:physician"]`)),
          { args: [phoneDest], timeoutMs: 12000, label: 'Phone Late Spectator receives Turn 2 move' },
        );
        assertZeroMapShift(latePhoneBaseRect, await getBoardMapRect(latePhoneSpectator), 'Phone Late Spectator Turn 2 Event Theater');

        // PASS 8: Mid-Game Step Away -> Host Proxy Toggle -> Spectator 1-Tap Claim Seat!
        await guestPhone.clickSelector('[data-open-menu]');
        await guestPhone.waitFor(() => Boolean(document.querySelector('[data-step-away]')), {
          timeoutMs: 8000,
          label: 'Phone Guest Step Away button in Menu',
        });
        await sleep(260);
        await guestPhone.clickSelector('[data-step-away]');
        await guestPhone.waitFor(() => Boolean(document.querySelector('[data-spectator-lens]')), {
          timeoutMs: 10000,
          label: 'Phone Guest transitioned to Spectator after Step Away',
        });

        // Host Sarah toggles Play for Logan (proxy) ON and OFF in Desktop SessionMenu
        await hostPage.clickSelector('[data-session]');
        await hostPage.waitFor(() => Boolean(document.querySelector('[data-proxy-seat="physician"]')), {
          timeoutMs: 10000,
          label: 'Host SessionMenu shows Play for physician proxy button',
        });
        await hostPage.clickSelector('[data-proxy-seat="physician"]');
        await hostPage.waitFor(
          () => document.querySelector('[data-proxy-seat="physician"]')?.getAttribute('aria-pressed') === 'true',
          { timeoutMs: 8000, label: 'Host proxy toggled ON for away physician' },
        );
        await hostPage.clickSelector('[data-proxy-seat="physician"]');
        await hostPage.waitFor(
          () => document.querySelector('[data-proxy-seat="physician"]')?.getAttribute('aria-pressed') === 'false',
          { timeoutMs: 8000, label: 'Host proxy toggled OFF' },
        );
        await hostPage.clickSelector('[data-session]'); // Close SessionMenu

        // Lobby Desktop Spectator sees golden 1-click Claim Physician button and takes over the open seat!
        await lobbySpectator.waitFor(() => Boolean(document.querySelector('[data-claim-seat="physician"]')), {
          timeoutMs: 10000,
          label: 'Desktop Spectator sees golden Claim Physician button',
        });
        await lobbySpectator.clickSelector('[data-claim-seat="physician"]');
        await lobbySpectator.waitFor(
          () =>
            !document.querySelector('[data-spectator-lens]') &&
            [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
          { timeoutMs: 10000, label: 'Desktop Spectator claimed open physician seat and gained live controls' },
        );
        summary.seatHandoffAndProxyVerified = true;

        // PASS 8: Keeper / Game Master Global Override Console over live WebRTC (if ELDER_SEALS_GM_PASS provided)
        if (GM_PASS) {
          await lobbySpectator.clickSelector('[data-session]');
          await lobbySpectator.waitFor(() => Boolean(document.querySelector('[data-open-keeper]')), {
            timeoutMs: 8000,
            label: 'SessionMenu Keeper Console entry',
          });
          await lobbySpectator.clickSelector('[data-open-keeper]');
          await lobbySpectator.waitFor(
            () => document.querySelector('[data-keeper-modal]')?.getAttribute('data-keeper-modal') === 'locked',
            { timeoutMs: 8000, label: 'Keeper Console opens locked by default' },
          );

          // Wrong Keeper passphrase is rejected cleanly
          await lobbySpectator.fill('[data-keeper-passphrase]', 'wrong-keeper-pass');
          await lobbySpectator.clickSelector('[data-keeper-unlock]');
          await lobbySpectator.waitFor(() => Boolean(document.querySelector('[data-keeper-refusal]')), {
            timeoutMs: 5000,
            label: 'Keeper Console refusal on wrong passphrase',
          });

          // Unlock with ELDER_SEALS_GM_PASS
          await lobbySpectator.fill('[data-keeper-passphrase]', GM_PASS);
          await lobbySpectator.clickSelector('[data-keeper-unlock]');
          await lobbySpectator.waitFor(
            () => document.querySelector('[data-keeper-modal]')?.getAttribute('data-keeper-modal') === 'unlocked',
            { timeoutMs: 8000, label: 'Keeper Console unlocked' },
          );
          await sleep(300);
          await assertZeroOverflow(lobbySpectator, 'Keeper Console Unlocked 1280x720');
          const keeperShot = await maybeCapture(lobbySpectator, 'e2e_pass8_keeper_console_live.png');
          if (keeperShot) summary.screenshots.keeperConsole1280 = keeperShot;

          // Live WebRTC Swap Seats between investigator & physician
          await lobbySpectator.clickSelector('[data-keeper-swap]');
          await sleep(250);

          // Toggle Control All Seats ON -> verify switch reflects true -> toggle back OFF
          await lobbySpectator.clickSelector('[data-keeper-control-all]');
          await lobbySpectator.waitFor(
            () => document.querySelector('[data-keeper-control-all]')?.getAttribute('aria-checked') === 'true',
            { timeoutMs: 8000, label: 'Keeper Control All Seats toggled ON' },
          );

          // Demote investigator seat to Spectator -> verify Move to Spectator works live, then promote a spectator right back!
          const demoteBtn = await lobbySpectator.eval(() => {
            const btn = document.querySelector('[data-keeper-demote]:not([disabled])');
            return btn?.getAttribute('data-keeper-demote') ?? null;
          });
          assert.ok(demoteBtn, 'Expected an active seat with Move to Spectator enabled');
          await lobbySpectator.clickSelector(`[data-keeper-demote="${demoteBtn}"]`);
          await lobbySpectator.waitFor(
            () => Boolean(document.querySelector('[data-keeper-promote]:not([disabled])')),
            { timeoutMs: 8000, label: 'Spectator list shows promotable spectator after demote' },
          );
          const promoteId = await lobbySpectator.eval(() =>
            document.querySelector('[data-keeper-promote]:not([disabled])')?.getAttribute('data-keeper-promote') ?? null,
          );
          assert.ok(promoteId, 'Expected promotable spectator ID');
          await lobbySpectator.clickSelector(`[data-keeper-promote="${promoteId}"]`);
          await sleep(250);

          // Turn off Control All Seats & close Keeper modal
          await lobbySpectator.clickSelector('[data-keeper-control-all]');
          await lobbySpectator.waitFor(
            () => document.querySelector('[data-keeper-control-all]')?.getAttribute('aria-checked') === 'false',
            { timeoutMs: 8000, label: 'Keeper Control All Seats toggled OFF' },
          );
          await lobbySpectator.clickSelector('[data-keeper-modal] button[aria-label="Close"]');
          await lobbySpectator.waitFor(() => !document.querySelector('[data-keeper-modal]'), {
            timeoutMs: 5000,
            label: 'Keeper Console closed',
          });
          summary.keeperGmConsoleVerified = true;
        }

        await assertZeroErrors(hostPage, 'Friend-as-Host Desktop tab (Sarah)');
        await assertZeroErrors(guestPhone, 'Phone-as-Guest tab (Logan 390x844)');
        await assertZeroErrors(lobbySpectator, 'Lobby Desktop Spectator tab (1280x720)');
        await assertZeroErrors(latePhoneSpectator, 'Late-Join Phone Spectator tab (390x844)');

        summary.friendHostPhoneGuestWebRtcVerified = true;
        summary.metrics.roomCode = roomCode;
        summary.metrics.hostName = 'Sarah';
        summary.metrics.guestName = 'Logan (390x844 Phone)';
        summary.metrics.hostSignalingMs = hostOpenMs;
        summary.metrics.webrtcConnectMs = webrtcConnectMs;
        summary.metrics.launchSyncMs = launchSyncMs;
        summary.metrics.pingSyncMs = pingSyncMs;
        summary.metrics.spectatorPingSyncMs = spectatorPingSyncMs;
        summary.metrics.lateJoinSyncMs = lateJoinSyncMs;
        summary.metrics.hostToGuestSyncMs = hostToGuestSyncMs;
        summary.metrics.guestToHostSyncMs = guestToHostSyncMs;
        summary.metrics.guestSawTheaterOnMove = guestSawSync.theater;
        summary.metrics.guestTurn2Title = guestTitle;
        console.log(
          `[7/8] Live 4-Tab WebRTC (Host Sarah + Phone Logan + Lobby Spectator + Mid-Game Phone Spectator + Presence Toasts + Seat Handoff + Keeper Console) verified (room=${roomCode}, connect=${webrtcConnectMs}ms, launch=${launchSyncMs}ms, ping=${pingSyncMs}ms, specPing=${spectatorPingSyncMs}ms, lateJoin=${lateJoinSyncMs}ms, H->G=${hostToGuestSyncMs}ms, G->H=${guestToHostSyncMs}ms, 0 errors).`,
        );
      } finally {
        await hostPage.close();
        await guestPhone.close();
        await lobbySpectator.close();
        await latePhoneSpectator.close();
      }
    }

    console.log('[8/8] E2E Summary:', JSON.stringify(summary, null, 2));
  } finally {
    await browser.close();
    await server.stop();
  }
}

main().catch((err) => {
  console.error('E2E FAILED:', err);
  process.exit(1);
});
