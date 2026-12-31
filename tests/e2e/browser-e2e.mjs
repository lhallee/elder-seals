/**
 * Full Real-Browser Headless Chromium E2E Suite for Elder Seals.
 *
 * Runs against the production `dist/` bundle served via `vite preview` and verifies:
 * 1. Security hygiene (0 plaintext ward passphrases / 0 private paths in repo & dist)
 * 2. Passphrase Ward Gate security (blocks direct, ?room=, ?fixture=, ?view= bypasses;
 *    rejects wrong passphrase; unlocks cleanly with ELDER_SEALS_WARD_PASS)
 * 3. Solo 4-Investigator playthrough at 1280x720 & 1440x900 (turns across investigators,
 *    Draw Cards + Event Resolution Theater auto-play & Pause/Resume/Speed/Step/Skip controls,
 *    telemetry action logging, completion auto-archiving, and JSONL export verification)
 * 4. Live 2-Tab Online WebRTC Multiplayer Sync (Host creates room, Guest opens ?room=,
 *    unlocks Ward Gate, auto-joins, selects investigator, readies up, Host launches,
 *    out-of-turn Guest lock, Host move sync + Event Theater, turn handoff to Guest,
 *    Guest move sync to Host, and real connect/sync latency measurements)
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
 * Resolves any open PendingPromptModal or banner prompt (shoggoth tie-break,
 * hand-limit discard, Old One choice, between Dread Rising) cleanly so automated
 * playthrough loops never stall.
 */
async function resolveAnyPendingPrompt(page) {
  return page.eval(() => {
    // 1. Check banner prompts (shoggoth_tie_break, atlach_nacha_choice, between_dread_rising, insane_seal_sanctuary)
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

    // 2. Check modal dialogs (hand_limit_discard, shudde_mell_loss, tsathoggua_discard, bowdoin_folio_order, etc.)
    const dialog = document.querySelector('[role="dialog"]');
    if (dialog) {
      const heading = (dialog.querySelector('h2')?.textContent ?? '').trim();
      const buttons = [...dialog.querySelectorAll('button')].filter(
        (b) =>
          !b.hasAttribute('disabled') &&
          !/close|study the board/i.test(`${b.getAttribute('aria-label') ?? ''} ${b.textContent ?? ''}`),
      );

      // Prefer enabled confirm / submit buttons
      const confirm = buttons.find((b) =>
        /accept the loss|surrender the cards|close the folio|continue|confirm|discard/i.test(
          b.textContent ?? '',
        ),
      );
      if (confirm) {
        confirm.click();
        return `dialog:${heading}`;
      }

      // Shudde M'ell stepper "+" buttons have aria-label="More, ..."
      const moreBtn = buttons.find((b) => /^More,/i.test(b.getAttribute('aria-label') ?? ''));
      if (moreBtn) {
        moreBtn.click();
        return `dialog_more:${heading}`;
      }

      // Tsathoggua card chips have aria-pressed="false"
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
    solo4pVerified: false,
    eventTheaterVerified: false,
    archiveJsonlVerified: false,
    multiplayerVerified: false,
    viewportsChecked: [],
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
      // 1a. Direct visit shows Ward Gate
      await wardPage.goto(server.url);
      await wardPage.waitFor(() => Boolean(document.querySelector('#ward')), {
        label: 'Initial Ward Gate',
      });
      await assertZeroOverflow(wardPage, 'Ward Gate 1440x900');

      // 1b. ?fixture=midgame_crisis MUST NOT bypass Ward Gate in production dist/
      await wardPage.goto(`${server.url}/?fixture=midgame_crisis&view=tabletop`);
      const blockedFixture = await wardPage.eval(() => Boolean(document.querySelector('#ward')));
      assert.equal(blockedFixture, true, '?fixture= bypassed Ward Gate in production dist!');

      // 1c. ?room=CASCO-4821 MUST NOT bypass Ward Gate and MUST show invite banner
      await wardPage.goto(`${server.url}/?room=CASCO-4821`);
      const inviteBanner = await wardPage.eval(() => {
        const hasInput = Boolean(document.querySelector('#ward'));
        const statusText = document.querySelector('[role="status"]')?.textContent ?? '';
        return { hasInput, statusText };
      });
      assert.equal(inviteBanner.hasInput, true, '?room= bypassed Ward Gate!');
      assert.match(inviteBanner.statusText, /CASCO-4821/, 'Ward Gate missing room invite banner!');

      // 1d. Rejects wrong passphrase
      await wardPage.fill('#ward', 'not-the-real-passphrase');
      await wardPage.clickSelector('button[type="submit"]');
      await wardPage.waitFor(
        () => (document.querySelector('#ward-error')?.textContent ?? '').includes('not the ward'),
        { label: 'Wrong passphrase refusal alert' },
      );

      // 1e. Unlocks with ELDER_SEALS_WARD_PASS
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
    // TEST 2: Solo 4-Investigator Playthrough + Event Theater + Telemetry/Archive
    // -----------------------------------------------------------------------
    const soloPage = await browser.newPage({ width: 1280, height: 720 });
    try {
      await soloPage.goto(server.url);
      await unlockWardOnPage(soloPage, WARD_PASS);
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-party="4"]')), {
        label: '4-Investigator party selector',
      });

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

      // Verify intro Event Theater plays automatically and clears on its own with delay!
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { timeoutMs: 5000, label: 'Intro Event Theater banner' },
      );
      await soloPage.waitFor(
        () => !document.querySelector('[aria-label="Event Theater"]'),
        { timeoutMs: 12000, label: 'Intro Event Theater auto-completion' },
      );
      await soloPage.waitFor(
        () => [...document.querySelectorAll('[role="toolbar"] button')].some((b) => /Walk/i.test(b.textContent ?? '')),
        { timeoutMs: 5000, label: 'ActionDock Walk button ready' },
      );
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1280x720');
      summary.viewportsChecked.push('Solo4PTabletop@1280x720');

      // Verify all 4 investigators rendered on tabletop
      const invCount = await soloPage.eval(
        () => new Set([...document.querySelectorAll('[data-token]')].map((el) => el.getAttribute('data-token')?.split(':')[1]).filter((t) => t && t !== 'cultist' && t !== 'shoggoth')).size,
      );
      assert.equal(invCount, 4, `Expected 4 investigator pawns on tabletop, found ${invCount}`);

      // Capture 4-Investigator Solo tabletop at 1280x720
      const soloShot = await maybeCapture(soloPage, 'e2e_solo_4p_1280x720.png');
      if (soloShot) summary.screenshots.solo4p1280 = soloShot;

      // Switch to 1440x900 and verify zero overflow there too
      await soloPage.setViewport(1440, 900);
      await sleep(200);
      await assertZeroOverflow(soloPage, 'Solo 4P Tabletop 1440x900');
      summary.viewportsChecked.push('Solo4PTabletop@1440x900');

      // Turn 1: Walk with Investigator 1, then End Actions -> Draw Cards -> verify Event Theater!
      await soloPage.clickButtonByText('Walk');
      const firstHot = await soloPage.waitFor(
        () => document.querySelector('[data-hot]')?.getAttribute('data-hot') ?? null,
        { label: 'Walk reachable target' },
      );
      await soloPage.clickSelector(`[data-node="${firstHot}"]`);
      await sleep(200);

      // Skip Walk event theater if open, then End Actions
      await soloPage.eval(() => {
        const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
        if (skip) skip.click();
      });
      await soloPage.waitFor(
        () => [...document.querySelectorAll('button')].some((b) => /End Actions/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true'),
        { label: 'End Actions button' },
      );
      await soloPage.clickButtonByText('End Actions');

      // Trigger Draw 2 Player Cards -> verify Event Resolution Theater plays automatically with delay + controls
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-phase-command]')), {
        label: 'Draw 2 Player Cards phase command',
      });
      await soloPage.clickSelector('[data-phase-command]');
      await soloPage.waitFor(
        () => Boolean(document.querySelector('[aria-label="Event Theater"]')),
        { label: 'Event Theater banner' },
      );
      await assertZeroOverflow(soloPage, 'Event Theater active 1440x900');

      // Verify auto-playback is running (Pause button present) & capture screenshot
      const theaterState1 = await soloPage.eval(() => {
        const bar = document.querySelector('[aria-label="Event Theater"] [role="progressbar"]');
        const pauseBtn = [...document.querySelectorAll('[aria-label="Event Theater"] button')].find((b) => /Pause/i.test(b.textContent ?? ''));
        return {
          hasPause: Boolean(pauseBtn),
          beat: Number(bar?.getAttribute('aria-valuenow') ?? 0),
          total: Number(bar?.getAttribute('aria-valuemax') ?? 0),
        };
      });
      assert.equal(theaterState1.hasPause, true, 'Event Theater did not start in auto-play mode (Pause button missing)');
      const theaterShot = await maybeCapture(soloPage, 'e2e_event_theater_1440x900.png');
      if (theaterShot) summary.screenshots.eventTheater = theaterShot;

      // Test Pause -> Resume -> Speed -> Step Next -> Skip All
      await soloPage.clickButtonByText('Pause');
      await soloPage.waitFor(
        () => [...document.querySelectorAll('[aria-label="Event Theater"] button')].some((b) => /Resume/i.test(b.textContent ?? '')),
        { label: 'Pause toggled to Resume' },
      );
      await soloPage.clickButtonByText('fast', { exact: false });
      const fastPressed = await soloPage.eval(() => {
        const b = [...document.querySelectorAll('[aria-label="Playback speed"] button')].find((el) => /fast/i.test(el.textContent ?? ''));
        return b?.getAttribute('aria-pressed') === 'true';
      });
      assert.equal(fastPressed, true, 'Fast speed button did not toggle aria-pressed');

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

      // Handle any mid-draw prompt, then Reveal Summoning Cards -> advance to Turn 2 (Investigator 2!)
      for (let i = 0; i < 6; i += 1) {
        const handled = await resolveAnyPendingPrompt(soloPage);
        if (!handled) break;
        await sleep(120);
      }

      if (await soloPage.eval(() => Boolean(document.querySelector('[data-phase-command]')))) {
        await soloPage.clickSelector('[data-phase-command]');
        await soloPage.waitFor(
          () => Boolean(document.querySelector('[aria-label="Event Theater"]')) || Boolean(document.querySelector('[role="dialog"]')),
          { label: 'Summoning Event Theater' },
        );
        await sleep(120);
        await soloPage.eval(() => {
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) skip.click();
        });
      }

      for (let i = 0; i < 6; i += 1) {
        const handled = await resolveAnyPendingPrompt(soloPage);
        if (!handled) break;
        await sleep(120);
      }

      // Verify Turn 2 started cleanly on Investigator 2!
      const turn2Text = await soloPage.waitFor(
        () => {
          const h = document.querySelector('header')?.textContent ?? '';
          return /Turn\s*2/i.test(h) ? h : null;
        },
        { label: 'Turn 2 after Turn 1 Summoning' },
      );
      assert.match(turn2Text, /Turn\s*2/i);

      // Verify live telemetry action counter in Study Archive (> 0 actions logged!)
      await soloPage.clickSelector('[data-session]');
      await soloPage.waitFor(
        () => [...document.querySelectorAll('button')].some((b) => /Study Archive/i.test(b.textContent ?? '')),
        { label: 'Session Menu Study Archive button' },
      );
      await soloPage.clickButtonByText('Study Archive');
      const liveLoggedText = await soloPage.waitFor(
        () => document.querySelector('[data-live-count]')?.textContent ?? null,
        { label: 'Live telemetry action count badge' },
      );
      const countMatch = /(\d+)\s+action/i.exec(liveLoggedText);
      assert.ok(countMatch && Number(countMatch[1]) >= 3, `Expected >=3 actions logged, got "${liveLoggedText}"`);
      await assertZeroOverflow(soloPage, 'Study Archive Modal 1440x900');
      await soloPage.eval(() => {
        const closeBtn = document.querySelector('[role="dialog"] button[aria-label*="Close"]');
        if (closeBtn) closeBtn.click();
      });

      // Continue cycling turns in this 4P Solo game until actual completion (victory/defeat)
      // so we test real auto-archive + real JSONL export from the UI!
      let loopGuard = 0;
      let reachedEnd = false;
      while (loopGuard < 140) {
        loopGuard += 1;
        const status = await soloPage.eval(() => {
          const body = document.body.textContent ?? '';
          if (/Log Game to GitHub DB/i.test(body)) return 'ended';
          const skip = [...document.querySelectorAll('button')].find((b) => /Skip All/i.test(b.textContent ?? ''));
          if (skip) {
            skip.click();
            return 'skipped_theater';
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
            // If Insane Illusionist must play relic or rare edge, click any non-disabled action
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
      assert.equal(reachedEnd, true, '4-Investigator Solo game did not reach end-game within 140 steps');

      // Verify game auto-saved to localStorage archive
      const archiveInfo = await soloPage.eval(() => {
        const raw = window.localStorage.getItem('elder_seals_telemetry_archive_v1');
        if (!raw) return null;
        const arr = JSON.parse(raw);
        return { count: arr.length, first: arr[0] };
      });
      assert.ok(archiveInfo && archiveInfo.count >= 1, 'Finished 4P game was not auto-archived to localStorage');
      assert.equal(archiveInfo.first.playerCount, 4);
      assert.ok(archiveInfo.first.totalActions >= 10);

      // Open Study Archive from EndGameModal, intercept Blob export for Export All as JSONL, & screenshot!
      await soloPage.clickButtonByText('Open Study Archive');
      await soloPage.waitFor(() => Boolean(document.querySelector('[data-run]')), {
        label: 'Archived run row in Study Archive',
      });
      // Wait for .a-rise dialog fade-in animation to settle completely before screenshot
      await sleep(450);
      await assertZeroOverflow(soloPage, 'Study Archive Modal with run 1440x900');
      const archiveShot = await maybeCapture(soloPage, 'e2e_study_archive_modal.png');
      if (archiveShot) summary.screenshots.studyArchive = archiveShot;

      // Intercept Blob creation to verify Export All as JSONL emits valid newline-delimited JSON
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
      const jsonlLines = exportedJsonl.trim().split(/\r?\n/);
      assert.equal(jsonlLines.length, archiveInfo.count);
      const parsedExport = JSON.parse(jsonlLines[0]);
      assert.equal(parsedExport.gameId, archiveInfo.first.gameId);
      assert.equal(parsedExport.playerCount, 4);

      await assertZeroErrors(soloPage, 'Solo 4-Investigator playthrough + Archive JSONL');
      summary.solo4pVerified = true;
      summary.archiveJsonlVerified = true;
      summary.metrics.solo4pTurns = archiveInfo.first.turnsPlayed;
      summary.metrics.solo4pActions = archiveInfo.first.totalActions;
      summary.metrics.solo4pOutcome = archiveInfo.first.outcome;
      console.log(
        `[3/5] Solo 4P playthrough + Event Theater + Archive JSONL verified (${archiveInfo.first.outcome}, ${archiveInfo.first.turnsPlayed}T, ${archiveInfo.first.totalActions} actions, 0 errors).`,
      );
    } finally {
      await soloPage.close();
    }

    // -----------------------------------------------------------------------
    // TEST 3: Live 2-Tab Online WebRTC Multiplayer Sync Test
    // -----------------------------------------------------------------------
    if (!SKIP_WEBRTC) {
      const hostPage = await browser.newPage({ width: 1440, height: 900 });
      const guestPage = await browser.newPage({ width: 1280, height: 720 });
      try {
        // Host opens site, unlocks Ward Gate, creates Online room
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

        // Guest opens ?room=<CODE>, sees Ward Gate invite banner, unlocks, auto-joins!
        await guestPage.goto(`${server.url}/?room=${encodeURIComponent(roomCode)}`);
        const guestInvite = await guestPage.waitFor(
          () => document.querySelector('[role="status"]')?.textContent ?? null,
          { label: 'Guest invite banner on Ward Gate' },
        );
        assert.match(guestInvite, new RegExp(roomCode));

        const connectStart = Date.now();
        await unlockWardOnPage(guestPage, WARD_PASS);

        // Wait for WebRTC DataChannel connect + 2 players in BOTH Host & Guest lobbies
        await hostPage.waitFor(
          () => document.querySelectorAll('button').length > 0 && /Waiting on|All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Host sees Guest joined WebRTC room' },
        );
        await guestPage.waitFor(
          () => /Connected/i.test(document.querySelector('[role="status"]')?.textContent ?? '') && /Not ready|Ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 25000, label: 'Guest WebRTC connected in lobby' },
        );
        const webrtcConnectMs = Date.now() - connectStart;

        // Host picks investigator, Guest picks physician and clicks Ready
        await hostPage.clickSelector('[data-choose="investigator"]');
        await guestPage.clickSelector('[data-choose="physician"]');
        await guestPage.clickButtonByText('Not ready');

        await hostPage.waitFor(
          () => /All hands are ready/i.test(document.body.textContent ?? ''),
          { timeoutMs: 12000, label: 'Host sees Guest ready' },
        );

        // Host launches game -> verify BOTH tabs enter Tabletop!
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

        // Clear/finish initial setup Event Theater on both Host and Guest before Host moves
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

        // Verify Guest CANNOT act on Host's turn (illegal out-of-turn blocked!)
        const guestLockedOutOfTurn = await guestPage.eval(() => {
          const walkBtn = [...document.querySelectorAll('[role="toolbar"] button')].find((b) =>
            /Walk/i.test(b.textContent ?? ''),
          );
          const status = document.querySelector('[role="toolbar"] [role="status"]')?.textContent ?? '';
          return { hasWalkBtn: Boolean(walkBtn), status };
        });
        assert.equal(
          guestLockedOutOfTurn.hasWalkBtn,
          false,
          'Guest should not have active Walk controls during Host turn!',
        );

        // Host Walks -> verify Guest receives synced pawn movement AND Event Theater playback!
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

        // Wait for pawn position on Guest to match after/during theater
        await guestPage.waitFor(
          (targetLoc) => Boolean(document.querySelector(`[data-token="${targetLoc}:investigator"]`)),
          { args: [hostWalkTarget], timeoutMs: 12000, label: 'Guest pawn position synced' },
        );

        // Capture live synced Guest multiplayer screenshot
        const mpShot = await maybeCapture(guestPage, 'e2e_multiplayer_synced_guest.png');
        if (mpShot) summary.screenshots.multiplayerGuest = mpShot;

        // Finish Host's turn (skip theaters, Draw -> Summon) so Guest gets Turn 2!
        let reachedGuestTurn2 = false;
        for (let step = 0; step < 50; step += 1) {
          const isTurn2 = await guestPage.eval(() => {
            const walkBtn = [...document.querySelectorAll('[role="toolbar"] button')].find(
              (b) => /Walk/i.test(b.textContent ?? '') && b.getAttribute('aria-disabled') !== 'true',
            );
            return Boolean(walkBtn);
          });
          if (isTurn2) {
            reachedGuestTurn2 = true;
            break;
          }

          // Clear theater on both tabs
          for (const p of [hostPage, guestPage]) {
            await p.eval(() => {
              const skip = [...document.querySelectorAll('button')].find((b) =>
                /Skip All/i.test(b.textContent ?? ''),
              );
              if (skip) skip.click();
            });
          }

          await hostPage.eval(() => {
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
          await sleep(180);
        }
        if (!reachedGuestTurn2) {
          const hostDiag = await hostPage.eval(() => ({
            header: document.querySelector('header')?.textContent?.trim(),
            toolbar: document.querySelector('[role="toolbar"]')?.textContent?.trim(),
            dialog: document.querySelector('[role="dialog"] h2')?.textContent?.trim() ?? null,
          }));
          const guestDiag = await guestPage.eval(() => ({
            header: document.querySelector('header')?.textContent?.trim(),
            toolbar: document.querySelector('[role="toolbar"]')?.textContent?.trim(),
            dialog: document.querySelector('[role="dialog"] h2')?.textContent?.trim() ?? null,
          }));
          throw new Error(
            `Guest did not reach Turn 2 Walk control. host=${JSON.stringify(hostDiag)} guest=${JSON.stringify(guestDiag)}`,
          );
        }

        // Verify Guest can now act on Turn 2 AND Host is now locked out-of-turn!
        const hostLockedOnGuestTurn = await hostPage.eval(() => {
          const walkBtn = [...document.querySelectorAll('[role="toolbar"] button')].find((b) =>
            /Walk/i.test(b.textContent ?? ''),
          );
          return !walkBtn;
        });
        assert.equal(hostLockedOnGuestTurn, true, 'Host should not be able to Walk on Guest turn!');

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
        summary.metrics.hostToGuestSyncMs = hostToGuestSyncMs;
        summary.metrics.guestToHostSyncMs = guestToHostSyncMs;
        summary.metrics.guestSawTheaterOnMove = guestSawSync.theater;
        console.log(
          `[4/5] Live 2-Tab WebRTC Multiplayer verified (room=${roomCode}, connect=${webrtcConnectMs}ms, launchSync=${launchSyncMs}ms, H->G=${hostToGuestSyncMs}ms, G->H=${guestToHostSyncMs}ms, 0 errors).`,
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
