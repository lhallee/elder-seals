/**
 * Full Real-Browser Headless Chromium E2E Suite for Elder Seals.
 *
 * Runs against the production `dist/` bundle served via `vite preview` and verifies:
 * 1. Security hygiene (0 plaintext ward passphrases / 0 private paths in repo & dist)
 * 2. Passphrase Ward Gate security (blocks direct, ?room=, ?fixture=, ?view= bypasses;
 *    rejects wrong passphrase; unlocks cleanly with ELDER_SEALS_WARD_PASS)
 * 3. Pass 4 & Pass 5 Solo 4-Investigator playthrough at 1280x720 & 1440x900:
 *    - Configurable Safe Undo Lobby toggle & live Undo rollback before RNG/reveals
 *    - 0px BoardMap SVG getBoundingClientRect() shift across Actions, Targeting,
 *      Threat Lens, Chronicle Overlay, Inline Guard Strip, and Event Theater
 *    - Always-visible Right Rail Inventory chips + 4-town Seal-Readiness strip +
 *      All Hands side-by-side modal
 *    - Dual-Tab Public Deck Ledger (Summoning Waves + Player Discard)
 *    - Weighted Event Resolution Theater auto-play + Pause/Resume/Speed/Step/Skip
 *    - Telemetry action logging, completion auto-archive, and JSONL export
 * 4. Live 2-Tab Online WebRTC Multiplayer Sync:
 *    - Host creates room, Guest opens ?room=, unlocks Ward Gate, auto-joins, sees
 *      host-controlled Safe Undo badge, picks investigator, readies up, Host launches
 *    - Collaborative WebRTC Map Ping (Host right-click -> Guest ripple sync latency)
 *    - Out-of-turn Guest lock, Host move sync + 0px-shift Event Theater on Guest
 *    - Turn handoff to Guest, Guest [Your Turn] document.title, Guest move sync to Host
 * 5. Zero console errors, zero uncaught page errors, and zero viewport overflow at
 *    1440x900 and 1280x720.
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
const SCREENSHOT_DIR = process.env.E2E_SCREENSHOT_DIR ? resolve(process.env.E2E_SCREENSHOT_DIR) : null;
const SKIP_WEBRTC = process.env.E2E_SKIP_WEBRTC === '1';
const LEGACY_WARD_HASH = '19542b1046e1b95a001975b11093d07d136828c1ed4530e56d69f69fa51172b4';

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
  const targets = ['src', 'dist', 'docs', 'tests', 'scripts', '.github', 'README.md'];
  const exts = new Set(['.ts', '.tsx', '.js', '.mjs', '.cjs', '.css', '.html', '.json', '.md', '.yml', '.yaml', '.svg']);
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
        if (entry.name === 'node_modules' || entry.name === '.git') continue;
        walk(full);
      } else if (entry.isFile()) {
        const dot = entry.name.lastIndexOf('.');
        const ext = dot >= 0 ? entry.name.slice(dot).toLowerCase() : '';
        if (exts.has(ext)) files.push(full);
      }
    }
  };

  for (const t of targets) walk(join(REPO_ROOT, t));

  const forbiddenDigests = new Set([sha256(WARD_PASS.toLowerCase()), LEGACY_WARD_HASH]);
  const lowerPass = WARD_PASS.toLowerCase();
  const tokenRe = /[A-Za-z0-9][A-Za-z0-9_-]{5,39}/g;
  const leaks = [];

  for (const f of files) {
    const content = readFileSync(f, 'utf8');
    if (content.toLowerCase().includes(lowerPass)) {
      leaks.push(`Plaintext ELDER_SEALS_WARD_PASS found in ${f}`);
    }
    const seen = new Set();
    let m;
    tokenRe.lastIndex = 0;
    while ((m = tokenRe.exec(content)) !== null) {
      const tok = m[0].toLowerCase();
      if (seen.has(tok)) continue;
      seen.add(tok);
      if (forbiddenDigests.has(sha256(tok))) {
        leaks.push(`Forbidden ward token hash match in ${f}`);
      }
    }
  }
  assert.deepEqual(leaks, [], `Security leak(s) detected: ${leaks.join('; ')}`);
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
  assert.ok(rect && rect.width > 200 && rect.height > 200, 'BoardMap SVG not rendered');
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

/**
 * Clicks End Actions and automatically confirms the Pass 5 inline guard strip
 * (`[data-guard-confirm]`) if unspent actions remain.
 */
async function endActionsWithGuard(page) {
  await page.clickButtonByText('End Actions');
  await sleep(120);
  await page.eval(() => {
    const confirm = document.querySelector('[data-guard-confirm]');
    if (confirm instanceof HTMLElement) confirm.click();
  });
}

/**
 * Resolves any open PendingPromptModal, banner prompt, or inline confirm guard cleanly.
 */
async function resolveAnyPendingPrompt(page) {
  return page.eval(() => {
    const guardConfirm = document.querySelector('[data-guard-confirm]');
    if (guardConfirm instanceof HTMLElement) {
      guardConfirm.click();
      return 'guard:confirm';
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
    zeroShiftMapVerified: false,
    teamInventoryVerified: false,
    safeUndoVerified: false,
    deckLedgerVerified: false,
    solo4pVerified: false,
    eventTheaterVerified: false,
    archiveJsonlVerified: false,
    multiplayerVerified: false,
    webrtcMapPingVerified: false,
    viewportsChecked: [],
    mapRects: {},
    metrics: {},
    screenshots: {},
  };

  summary.securityFilesScanned = auditRepoAndDistSecurity();
  console.log(`[1/5] Security scan passed: 0 leaks across ${summary.securityFilesScanned} files.`);

  const server = await startPreviewServer();
  const browser = await launchBrowser();

  try {
    // -----------------------------------------------------------------------
    // TEST 1: Passphrase Ward Gate Security & Bypass Hardening
    // -----------------------------------------------------------------------
    const wardPage = await browser.newPage({ width: 1440, height: 900 });
    try {
      await wardPage.goto(server.url);
      await wardPage.waitFor(() => Boolean(document.querySelector('#ward')), {
        label: 'Initial Ward Gate',
      });
      await assertZeroOverflow(wardPage, 'Ward Gate 1440x900');

      await wardPage.goto(`${server.url}/?fixture=midgame_crisis&view=tabletop`);
      const blockedFixture = await wardPage.eval(() => Boolean(document.querySelector('#ward')));
      assert.equal(blockedFixture, true, '?fixture= bypassed Ward Gate in production dist!');

      await wardPage.goto(`${server.url}/?room=CASCO-4821`);
      const inviteBanner = await wardPage.eval(() => ({
        hasInput: Boolean(document.querySelector('#ward')),
        statusText: document.querySelector('[role="status"]')?.textContent ?? '',
      }));
      assert.equal(inviteBanner.hasInput, true, '?room= bypassed Ward Gate!');
      assert.match(inviteBanner.statusText, /CASCO-4821/, 'Ward Gate missing room invite banner!');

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
      console.log('[2/5] Ward Gate security & bypass hardening verified (0 errors).');
    } finally {
      await wardPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 2: Solo 4P + Zero-Shift Map + Team Inventory + Safe Undo + Theater + Archive
    // -----------------------------------------------------------------------
    const soloPage = await browser.newPage({ width: 1280, height: 720 });
    try {
      await soloPage.goto(server.url);
      await unlockWardOnPage(soloPage, WARD_PASS);
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-party="4"]')), {
        label: '4-Investigator party selector',
      });

      // Verify configurable Safe Undo toggle in Lobby (On -> Off -> On)
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-safe-undo]')), {
        label: 'Safe Undo Lobby switch',
      });
      const initialUndoState = await soloPage.eval(() =>
        document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked'),
      );
      assert.equal(initialUndoState, 'true', 'Safe Undo should default to On');
      await soloPage.clickSelector('[data-safe-undo]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked')),
        'false',
        'Safe Undo switch did not toggle Off',
      );
      await soloPage.clickSelector('[data-safe-undo]');
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-safe-undo]')?.getAttribute('aria-checked')),
        'true',
        'Safe Undo switch did not toggle back On',
      );

      // Select Solo 4 Investigators & Randomize Party
      await soloPage.clickSelector('[data-mode="solo"]');
      await soloPage.clickSelector('[data-party="4"]');
      await soloPage.waitFor(
        () => document.querySelectorAll('[data-seat]').length === 4,
        { label: '4 seated rows in Solo Lobby' },
      );
      await soloPage.clickButtonByText('Randomize Party');
      await assertZeroOverflow(soloPage, 'Solo 4P Lobby 1280x720');
      summary.viewportsChecked.push('Solo4PLobby@1280x720');

      // Launch 4-Investigator Solo Expedition
      await soloPage.clickButtonByText('Launch Expedition');
      await soloPage.waitFor(
        () => Boolean(document.querySelector('svg[aria-label*="Maine coast"]')),
        { label: 'Live 4P Solo Tabletop' },
      );

      // Capture BoardMap rect DURING intro Event Theater at 1280x720
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { timeoutMs: 5000, label: 'Intro Event Theater banner' },
      );
      const rect1280Theater = await getBoardMapRect(soloPage);

      // Wait for weighted intro Event Theater auto-completion
      await soloPage.waitFor(
        () => !document.querySelector('[aria-label="Event Theater"]'),
        { timeoutMs: 12000, label: 'Intro Event Theater auto-completion' },
      );
      await soloPage.waitFor(
        () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        { timeoutMs: 5000, label: 'ActionDock Walk button ready' },
      );

      // ZERO-SHIFT ASSERTION AT 1280x720 across Actions, Theater, Targeting, Threat Lens, Chronicle, Inline Guard!
      const rect1280Actions = await getBoardMapRect(soloPage);
      assertZeroMapShift(rect1280Actions, rect1280Theater, '1280x720 Intro Event Theater');

      // Targeting (Walk armed)
      await soloPage.clickButtonByText('Walk');
      await sleep(100);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), '1280x720 Walk Targeting');
      await soloPage.clickButtonByText('Walk'); // Disarm

      // Threat Lens ON
      await soloPage.clickSelector('[data-lens-toggle]');
      await sleep(100);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), '1280x720 Threat Lens');
      await soloPage.clickSelector('[data-lens-toggle]');

      // Floating Chronicle OPEN
      await soloPage.clickSelector('[data-chronicle-toggle]');
      await sleep(150);
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), '1280x720 Floating Chronicle');
      await soloPage.clickSelector('[data-chronicle-toggle]');

      // Inline Guard Strip (End Actions with unspent actions -> Cancel)
      await soloPage.clickButtonByText('End Actions');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-guard-cancel]')), {
        label: 'Inline End Actions guard strip',
      });
      assertZeroMapShift(rect1280Actions, await getBoardMapRect(soloPage), '1280x720 Inline Guard Strip');
      await soloPage.clickSelector('[data-guard-cancel]');
      await sleep(100);

      summary.mapRects['1280x720'] = rect1280Actions;
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1280x720');
      summary.viewportsChecked.push('Solo4PTabletop@1280x720');

      // Verify Pass 4 Right Rail Team Seal-Readiness strip & 4 investigator pawns
      const sealCount = await soloPage.eval(() => document.querySelectorAll('[data-seal]').length);
      assert.equal(sealCount, 4, `Expected 4 towns in Team Seal-Readiness strip, found ${sealCount}`);
      const invCount = await soloPage.eval(
        () => new Set([...document.querySelectorAll('[data-token]')].map((el) => el.getAttribute('data-token')?.split(':')[1]).filter((t) => t && t !== 'cultist' && t !== 'shoggoth')).size,
      );
      assert.equal(invCount, 4, `Expected 4 investigator pawns on tabletop, found ${invCount}`);

      // Capture 4P Tabletop with Pass 4 Inventory chips + Seal Strip + Pass 5 Fixed 88px Game Stage at 1280x720!
      const soloShot = await maybeCapture(soloPage, 'e2e_pass5_zero_shift_1280x720.png');
      if (soloShot) summary.screenshots.solo4p1280 = soloShot;

      // Open Pass 4 All Hands modal at 1280x720, verify 4 columns & zero overflow, then inspect at 1440x900
      await soloPage.clickSelector('[data-all-hands]');
      await soloPage.waitFor(() => document.querySelectorAll('[data-whereabouts]').length === 4, {
        label: 'All Hands 4-investigator columns',
      });
      await sleep(400);
      await assertZeroOverflow(soloPage, 'All Hands 4P Modal 1280x720');
      summary.viewportsChecked.push('AllHands4P@1280x720');

      await soloPage.setViewport(1440, 900);
      await sleep(250);
      await assertZeroOverflow(soloPage, 'All Hands 4P Modal 1440x900');
      summary.viewportsChecked.push('AllHands4P@1440x900');
      const allHandsShot = await maybeCapture(soloPage, 'e2e_pass4_all_hands_4p.png');
      if (allHandsShot) summary.screenshots.allHands4p = allHandsShot;
      summary.teamInventoryVerified = true;

      // Close All Hands modal
      await soloPage.eval(() => {
        const closeBtn = document.querySelector('[role="dialog"] button[aria-label="Close"]');
        if (closeBtn instanceof HTMLElement) closeBtn.click();
      });
      await soloPage.waitFor(() => !document.querySelector('[role="dialog"]'), {
        label: 'All Hands closed',
      });

      // ZERO-SHIFT BASELINE AT 1440x900
      const rect1440Actions = await getBoardMapRect(soloPage);
      summary.mapRects['1440x900'] = rect1440Actions;
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1440x900');
      summary.viewportsChecked.push('Solo4PTabletop@1440x900');

      // PASS 5 SAFE UNDO ROLLBACK TEST: Walk 1 step -> click Undo -> verify restored to Union Station!
      assert.equal(
        await soloPage.eval(() => document.querySelector('[data-undo]')?.getAttribute('aria-disabled')),
        'true',
        'Undo should be disabled before any action is taken',
      );
      const activeInvId = await soloPage.eval(() => {
        const tokens = [...document.querySelectorAll('[data-token^="union_station:"]')].map((el) =>
          el.getAttribute('data-token')?.split(':')[1],
        );
        return tokens.find((t) => t && t !== 'cultist' && t !== 'shoggoth') ?? null;
      });
      assert.ok(activeInvId, 'Could not identify active investigator at union_station');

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
        { label: 'Undo button enabled after Walk' },
      );
      assert.equal(
        await soloPage.eval((loc) => Boolean(document.querySelector(`[data-token^="${loc}:"]`)), firstHot),
        true,
        'Investigator pawn did not move to walked location',
      );

      // Click Undo -> verify investigator moved back to union_station and Undo disables cleanly!
      await soloPage.clickSelector('[data-undo]');
      await soloPage.waitFor(
        () => document.querySelector('[data-undo]')?.getAttribute('aria-disabled') === 'true',
        { label: 'Undo disabled after rollback' },
      );
      const countAtStartAfterUndo = await soloPage.eval(
        () =>
          [...document.querySelectorAll('[data-token^="union_station:"]')].filter((el) => {
            const k = el.getAttribute('data-token')?.split(':')[1];
            return k && k !== 'cultist' && k !== 'shoggoth';
          }).length,
      );
      assert.equal(countAtStartAfterUndo, 4, 'Safe Undo did not restore all 4 investigators to union_station');
      summary.safeUndoVerified = true;

      // Walk again, then End Actions (confirming Pass 5 inline guard!) -> Draw Cards -> verify 0px shift during Event Theater!
      await soloPage.clickButtonByText('Walk');
      const walk2Target = await soloPage.waitFor(
        () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
        { label: 'Walk target after Undo' },
      );
      await soloPage.clickSelector(`[data-node="${walk2Target}"]`);
      await sleep(150);
      await soloPage.eval(() => {
        const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
        if (skip) skip.click();
      });

      await endActionsWithGuard(soloPage);
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-phase-command]')), {
        label: 'Draw 2 Player Cards phase command',
      });
      await soloPage.clickSelector('[data-phase-command]');
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { label: 'Event Theater inside Fixed Game Stage' },
      );

      // ZERO-SHIFT ASSERTION AT 1440x900 DURING EVENT THEATER!
      assertZeroMapShift(rect1440Actions, await getBoardMapRect(soloPage), '1440x900 Draw Cards Event Theater');
      summary.zeroShiftMapVerified = true;

      // Test Pause -> Resume -> Speed -> Step Next -> Skip All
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
      await soloPage.waitFor(
        () => !document.querySelector('[aria-label="Event Theater"]'),
        { label: 'Event Theater cleared after Skip All' },
      );
      summary.eventTheaterVerified = true;

      // Verify Pass 5 Dual-Tab Public Deck Ledger (click TopAltar Discard)
      await soloPage.clickButtonByText('Discard');
      await soloPage.waitFor(
        () => /Summoning Waves/i.test(document.querySelector('[role="dialog"]')?.textContent ?? ''),
        { label: 'Dual-Tab Deck Ledger Summoning Waves' },
      );
      assert.match(
        await soloPage.eval(() => document.querySelector('[role="dialog"]')?.textContent ?? ''),
        /Player Discard/i,
      );
      await soloPage.eval(() => {
        const closeBtn = document.querySelector('[role="dialog"] button[aria-label="Close"]');
        if (closeBtn instanceof HTMLElement) closeBtn.click();
      });
      summary.deckLedgerVerified = true;

      // Finish 4P Solo game to actual Victory/Defeat -> verify Auto-Archive + JSONL export!
      let loopGuard = 0;
      let reachedEnd = false;
      while (loopGuard < 160) {
        loopGuard += 1;
        const status = await soloPage.eval(() => {
          const body = document.body.textContent ?? '';
          if (/Log Game to GitHub DB/i.test(body)) return 'ended';
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) {
            skip.click();
            return 'skipped_theater';
          }
          const guardConfirm = document.querySelector('[data-guard-confirm]');
          if (guardConfirm instanceof HTMLElement) {
            guardConfirm.click();
            return 'guard_confirm';
          }
          const phaseBtn = document.querySelector('[data-phase-command]');
          if (phaseBtn && !phaseBtn.hasAttribute('disabled')) {
            phaseBtn.click();
            return 'phase_cmd';
          }
          const endBtn = [...document.querySelectorAll('[role="toolbar"] button')].find(
            (b) => /End Actions/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true',
          );
          if (endBtn) {
            endBtn.click();
            return 'end_actions';
          }
          return 'prompt_or_wait';
        });

        if (status === 'ended') {
          reachedEnd = true;
          break;
        }
        if (status === 'prompt_or_wait') {
          const p = await resolveAnyPendingPrompt(soloPage);
          if (!p) {
            await soloPage.eval(() => {
              const hot = document.querySelector('[data-hot]');
              if (hot) {
                const id = hot.getAttribute('data-hot');
                const g = id ? document.querySelector(`[data-node="${id}"]`) : null;
                if (g) g.dispatchEvent(new MouseEvent('click', { bubbles: true }));
              }
            });
          }
        }
        await sleep(55);
      }
      assert.equal(reachedEnd, true, '4-Investigator Solo game did not reach end-game within 160 steps');

      const archiveInfo = await soloPage.eval(() => {
        const raw = window.localStorage.getItem('elder_seals_telemetry_archive_v1');
        if (!raw) return null;
        const arr = JSON.parse(raw);
        return { count: arr.length, first: arr[0] };
      });
      assert.ok(archiveInfo && archiveInfo.count >= 1, 'Finished 4P game was not auto-archived');
      assert.equal(archiveInfo.first.playerCount, 4);
      assert.equal(archiveInfo.first.allowUndo, true);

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
      assert.ok(exportedJsonl && exportedJsonl.trim().length > 0, 'Export All as JSONL produced empty output');
      const parsedExport = JSON.parse(exportedJsonl.trim().split(/\r?\n/)[0]);
      assert.equal(parsedExport.gameId, archiveInfo.first.gameId);
      assert.equal(parsedExport.allowUndo, true);

      await assertZeroErrors(soloPage, 'Solo 4P Pass 4/5 playthrough');
      summary.solo4pVerified = true;
      summary.archiveJsonlVerified = true;
      summary.metrics.solo4pTurns = archiveInfo.first.turnsPlayed;
      summary.metrics.solo4pActions = archiveInfo.first.totalActions;
      summary.metrics.solo4pOutcome = archiveInfo.first.outcome;
      console.log(
        `[3/5] Solo 4P + 0px-Shift Map + Team Inventory + Safe Undo + Deck Ledger + Archive JSONL verified (${archiveInfo.first.outcome}, ${archiveInfo.first.turnsPlayed}T, ${archiveInfo.first.totalActions} actions, 0 errors).`,
      );
    } finally {
      await soloPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 3: Live 2-Tab Online WebRTC Multiplayer Sync + Collaborative Map Ping
    // -----------------------------------------------------------------------
    if (!SKIP_WEBRTC) {
      const hostPage = await browser.newPage({ width: 1440, height: 900 });
      const guestPage = await browser.newPage({ width: 1280, height: 720 });
      try {
        await hostPage.goto(server.url);
        await unlockWardOnPage(hostPage, WARD_PASS);
        await hostPage.clickSelector('[data-mode="online"]');
        await hostPage.clickButtonByText('Host a New Room');

        const hostOpenStart = Date.now();
        const roomCode = await hostPage.waitFor(
          () => {
            const codeEl = [...document.querySelectorAll('.num')].find((el) =>
              /^[A-Z]{3,8}-\d{4}$/.test((el.textContent ?? '').trim()),
            );
            const statusEl = document.querySelector('[role="status"]');
            if (!codeEl || !/Connected/i.test(statusEl?.textContent ?? '')) return null;
            return (codeEl.textContent ?? '').trim();
          },
          { timeoutMs: 25000, label: 'Host PeerJS room open & connected' },
        );
        const hostOpenMs = Date.now() - hostOpenStart;

        await guestPage.goto(`${server.url}/?room=${encodeURIComponent(roomCode)}`);
        const guestInvite = await guestPage.waitFor(
          () => document.querySelector('[role="status"]')?.textContent ?? null,
          { label: 'Guest invite banner on Ward Gate' },
        );
        assert.match(guestInvite, new RegExp(roomCode));

        const connectStart = Date.now();
        await unlockWardOnPage(guestPage, WARD_PASS);

        await hostPage.waitFor(
          () => /Waiting on|All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Host sees Guest joined WebRTC room' },
        );
        await guestPage.waitFor(
          () => /Connected/i.test(document.querySelector('[role="status"]')?.textContent ?? '') && /Not ready|Ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Guest WebRTC connected in lobby' },
        );
        const webrtcConnectMs = Date.now() - connectStart;

        // Verify Guest sees host-controlled Safe Undo read-only badge
        const guestUndoBadge = await guestPage.eval(
          () => document.querySelector('[data-safe-undo]')?.textContent ?? '',
        );
        assert.match(guestUndoBadge, /Safe Undo: On/i, 'Guest missing Safe Undo status badge');

        await hostPage.clickSelector('[data-choose="investigator"]');
        await guestPage.clickSelector('[data-choose="physician"]');
        await guestPage.clickButtonByText('Not ready');

        await hostPage.waitFor(
          () => /All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 12000, label: 'Host sees Guest ready' },
        );

        const launchStart = Date.now();
        await hostPage.clickButtonByText('Launch Expedition');
        await hostPage.waitFor(
          () => Boolean(document.querySelector('svg[aria-label*="Maine coast"]')),
          { timeoutMs: 12000, label: 'Host tabletop mounted' },
        );
        await guestPage.waitFor(
          () => Boolean(document.querySelector('svg[aria-label*="Maine coast"]')),
          { timeoutMs: 12000, label: 'Guest tabletop synced from Host' },
        );
        const launchSyncMs = Date.now() - launchStart;
        await assertZeroOverflow(guestPage, 'Multiplayer Guest Tabletop 1280x720');
        summary.viewportsChecked.push('MultiplayerGuest@1280x720');

        // Clear initial setup Event Theater on both Host and Guest
        for (const p of [hostPage, guestPage]) {
          await p.eval(() => {
            const skip = [...document.querySelectorAll('button')].find((b) =>
              /Skip All/i.test(b.textContent ?? ''),
            );
            if (skip) skip.click();
          });
        }
        await hostPage.waitFor(
          () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
          { timeoutMs: 10000, label: 'Host Walk button unlocked after setup' },
        );
        await guestPage.waitFor(
          () => !document.querySelector('[aria-label="Event Theater"]'),
          { timeoutMs: 10000, label: 'Guest setup theater cleared' },
        );

        const guestBaseRect = await getBoardMapRect(guestPage);

        // PASS 5 COLLABORATIVE WEBRTC MAP PING TEST: Host right-clicks Portland Head Light -> Guest renders ripple!
        const pingStart = Date.now();
        await hostPage.eval(() => {
          const node = document.querySelector('[data-node="portland_head_light"]');
          if (!node) throw new Error('portland_head_light node missing');
          node.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 }));
        });
        await guestPage.waitFor(
          () => Boolean(document.querySelector('[data-ping="portland_head_light"]')),
          { timeoutMs: 8000, label: 'Guest receives WebRTC Map Ping ripple' },
        );
        const pingSyncMs = Date.now() - pingStart;
        summary.webrtcMapPingVerified = true;

        // Verify Guest CANNOT act on Host's turn
        const guestHasWalkOnTurn1 = await guestPage.eval(() =>
          [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        );
        assert.equal(guestHasWalkOnTurn1, false, 'Guest should not have active Walk controls during Host turn!');

        // Host Walks -> verify Guest receives synced move, Event Theater, and 0px map shift!
        await hostPage.clickButtonByText('Walk');
        const hostWalkTarget = await hostPage.waitFor(
          () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
          { label: 'Host reachable walk node' },
        );
        const moveSyncStart = Date.now();
        await hostPage.clickSelector(`[data-node="${hostWalkTarget}"]`);

        const guestSawSync = await guestPage.waitFor(
          (targetLoc) => {
            const theater = Boolean(document.querySelector('[aria-label="Event Theater"]'));
            const movedPawn = Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`));
            return theater || movedPawn ? { theater, movedPawn } : null;
          },
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Guest receives Host move sync & Event Theater' },
        );
        const hostToGuestSyncMs = Date.now() - moveSyncStart;
        assertZeroMapShift(guestBaseRect, await getBoardMapRect(guestPage), 'Guest 1280x720 Synced Event Theater');

        await guestPage.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`)),
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Guest pawn position synced' },
        );

        // Send a fresh ping right before screenshot so the live Guest shot showcases BOTH Ping ripple + Synced Event Theater!
        await hostPage.eval(() => {
          const node = document.querySelector('[data-node="portland_head_light"]');
          if (node) node.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 }));
        });
        await sleep(180);
        const mpShot = await maybeCapture(guestPage, 'e2e_pass5_multiplayer_ping_sync.png');
        if (mpShot) summary.screenshots.multiplayerGuest = mpShot;

        // Finish Host's turn (handling Pass 5 [data-guard-confirm]!) so Guest gets Turn 2!
        let reachedGuestTurn2 = false;
        for (let step = 0; step < 50; step += 1) {
          const isTurn2 = await guestPage.eval(() =>
            [...document.querySelectorAll('[role="toolbar"] button')].some(
              (b) => /Walk/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true',
            ),
          );
          if (isTurn2) {
            reachedGuestTurn2 = true;
            break;
          }

          for (const p of [hostPage, guestPage]) {
            await p.eval(() => {
              const skip = [...document.querySelectorAll('button')].find((b) =>
                /Skip All/i.test(b.textContent ?? ''),
              );
              if (skip) skip.click();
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
          await resolveAnyPendingPrompt(guestPage);
          await sleep(160);
        }
        assert.equal(reachedGuestTurn2, true, 'Guest did not reach Turn 2 Walk control');

        // Verify Guest tab title updated with [Your Turn]
        const guestTitle = await guestPage.eval(() => document.title);
        assert.match(guestTitle, /\[Your Turn\]/i, `Expected Guest document.title to contain [Your Turn], got "${guestTitle}"`);

        // Verify Host is locked out-of-turn on Turn 2
        const hostHasWalkOnTurn2 = await hostPage.eval(() =>
          [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        );
        assert.equal(hostHasWalkOnTurn2, false, 'Host should not be able to Walk on Guest turn!');

        // Guest Walks -> Host receives synced Turn 2 move!
        await guestPage.clickButtonByText('Walk');
        const guestWalkTarget = await guestPage.waitFor(
          () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
          { label: 'Guest reachable walk node on Turn 2' },
        );
        const guestMoveStart = Date.now();
        await guestPage.clickSelector(`[data-node="${guestWalkTarget}"]`);
        await hostPage.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:physician"]`)),
          { args: [guestWalkTarget], timeoutMs: 12000, label: 'Host receives Guest Turn 2 move' },
        );
        const guestToHostSyncMs = Date.now() - guestMoveStart;

        await assertZeroErrors(hostPage, 'Multiplayer Host tab');
        await assertZeroErrors(guestPage, 'Multiplayer Guest tab');

        summary.multiplayerVerified = true;
        summary.metrics.roomCode = roomCode;
        summary.metrics.hostSignalingMs = hostOpenMs;
        summary.metrics.webrtcConnectMs = webrtcConnectMs;
        summary.metrics.launchSyncMs = launchSyncMs;
        summary.metrics.pingSyncMs = pingSyncMs;
        summary.metrics.hostToGuestSyncMs = hostToGuestSyncMs;
        summary.metrics.guestToHostSyncMs = guestToHostSyncMs;
        summary.metrics.guestSawTheaterOnMove = guestSawSync.theater;
        summary.metrics.guestTurn2Title = guestTitle;
        console.log(
          `[4/5] Live 2-Tab WebRTC Multiplayer + Map Ping verified (room=${roomCode}, connect=${webrtcConnectMs}ms, launch=${launchSyncMs}ms, ping=${pingSyncMs}ms, H->G=${hostToGuestSyncMs}ms, G->H=${guestToHostSyncMs}ms, 0 errors).`,
        );
      } finally {
        await hostPage.close();
        await guestPage.close();
      }
    }

    console.log('[5/5] E2E Summary:', JSON.stringify(summary, null, 2));
  } finally {
    await browser.close();
    await server.stop();
  }
}

main().catch((err) => {
  console.error('E2E FAILED:', err);
  process.exit(1);
});
