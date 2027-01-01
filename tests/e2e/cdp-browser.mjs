/**
 * Zero-dependency Headless Chromium CDP driver (Node 22+/24+ native WebSocket)
 * for Elder Seals real-browser E2E verification, 2-tab WebRTC multiplayer tests,
 * viewport overflow checks, and screenshot capture.
 */

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

export function findChromeExecutable() {
  if (process.env.CHROME_PATH && existsSync(process.env.CHROME_PATH)) {
    return process.env.CHROME_PATH;
  }

  const candidates = [];

  if (process.platform === 'win32') {
    const localAppData = process.env.LOCALAPPDATA ?? '';
    if (localAppData) {
      const pwRoot = join(localAppData, 'ms-playwright');
      if (existsSync(pwRoot)) {
        try {
          for (const entry of readdirSync(pwRoot)) {
            if (entry.startsWith('chromium-')) {
              candidates.push(join(pwRoot, entry, 'chrome-win64', 'chrome.exe'));
              candidates.push(join(pwRoot, entry, 'chrome-win', 'chrome.exe'));
            }
          }
        } catch {
          // Ignore directory scan errors.
        }
      }
      candidates.push(join(localAppData, 'Google', 'Chrome', 'Application', 'chrome.exe'));
    }
    candidates.push(
      'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    );
  } else if (process.platform === 'darwin') {
    candidates.push(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
    );
  } else {
    candidates.push(
      '/usr/bin/google-chrome',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
    );
  }

  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error('Could not find Chrome/Chromium executable. Set CHROME_PATH env var.');
}

class CdpConnection {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();

    ws.onmessage = (ev) => {
      const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : String(ev.data));
      if (msg.id !== undefined) {
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          if (msg.error) {
            entry.reject(new Error(`CDP ${entry.method} error: ${msg.error.message}`));
          } else {
            entry.resolve(msg.result ?? {});
          }
        }
        return;
      }
      const key = `${msg.sessionId ?? ''}:${msg.method}`;
      const handlers = this.listeners.get(key);
      if (handlers) {
        for (const h of handlers) h(msg.params ?? {});
      }
    };

    ws.onerror = (err) => {
      for (const [, entry] of this.pending) {
        entry.reject(new Error(`CDP WebSocket error: ${String(err?.message ?? err)}`));
      }
      this.pending.clear();
    };
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
    return new Promise((resolvePromise, rejectPromise) => {
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, method });
      this.ws.send(JSON.stringify(payload));
    });
  }

  on(sessionId, method, handler) {
    const key = `${sessionId ?? ''}:${method}`;
    let list = this.listeners.get(key);
    if (!list) {
      list = [];
      this.listeners.set(key, list);
    }
    list.push(handler);
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // Ignore close errors.
    }
  }
}

export class CdpPage {
  constructor(cdp, targetId, sessionId, browserContextId) {
    this.cdp = cdp;
    this.targetId = targetId;
    this.sessionId = sessionId;
    this.browserContextId = browserContextId;
    this.consoleErrors = [];
    this.pageErrors = [];
    this.consoleWarnings = [];
    this.networkRequests = [];

    cdp.on(sessionId, 'Network.requestWillBeSent', (params) => {
      const reqUrl = params.request?.url;
      if (typeof reqUrl === 'string') {
        this.networkRequests.push(reqUrl);
      }
    });

    cdp.on(sessionId, 'Runtime.consoleAPICalled', (params) => {
      const text = (params.args ?? [])
        .map((arg) => arg.value ?? arg.description ?? '')
        .join(' ')
        .trim();
      if (params.type === 'error') {
        this.consoleErrors.push(text || '(console.error)');
      } else if (params.type === 'warning') {
        this.consoleWarnings.push(text);
      }
    });

    cdp.on(sessionId, 'Runtime.exceptionThrown', (params) => {
      const detail = params.exceptionDetails;
      const msg =
        detail?.exception?.description ??
        detail?.text ??
        'Unhandled page exception';
      this.pageErrors.push(msg);
    });

    cdp.on(sessionId, 'Log.entryAdded', (params) => {
      if (params.entry?.level === 'error') {
        const urlPart = params.entry.url ? ` (${params.entry.url})` : '';
        this.consoleErrors.push(`[Log] ${params.entry.text ?? ''}${urlPart}`);
      }
    });
  }

  send(method, params = {}) {
    return this.cdp.send(method, params, this.sessionId);
  }

  async setViewport(width, height) {
    await this.send('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: false,
    });
  }

  async goto(url, { waitMs = 450 } = {}) {
    const loadPromise = new Promise((res) => {
      const handler = () => res();
      this.cdp.on(this.sessionId, 'Page.loadEventFired', handler);
      setTimeout(res, 15000);
    });
    await this.send('Page.navigate', { url });
    await loadPromise;
    await new Promise((r) => setTimeout(r, waitMs));
  }

  async eval(fn, ...args) {
    const serializedArgs = args.map((a) => JSON.stringify(a)).join(',');
    const expression =
      typeof fn === 'function'
        ? `(${fn.toString()})(${serializedArgs})`
        : String(fn);
    const result = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (result.exceptionDetails) {
      const errText =
        result.exceptionDetails.exception?.description ??
        result.exceptionDetails.text ??
        'Evaluation failed';
      throw new Error(`Page eval error: ${errText}`);
    }
    return result.result?.value;
  }

  async waitFor(fn, { args = [], timeoutMs = 15000, intervalMs = 100, label = 'condition' } = {}) {
    const start = Date.now();
    let lastValue = null;
    while (Date.now() - start < timeoutMs) {
      lastValue = await this.eval(fn, ...args);
      if (lastValue) {
        return lastValue;
      }
      await new Promise((r) => setTimeout(r, intervalMs));
    }
    throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label} (last=${JSON.stringify(lastValue)})`);
  }

  async fill(selector, value) {
    const ok = await this.eval(
      (sel, val) => {
        const el = document.querySelector(sel);
        if (!el || !(el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)) {
          return false;
        }
        el.focus();
        const proto =
          el instanceof HTMLTextAreaElement
            ? HTMLTextAreaElement.prototype
            : HTMLInputElement.prototype;
        const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (setter) {
          setter.call(el, val);
        } else {
          el.value = val;
        }
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
      },
      selector,
      value,
    );
    if (!ok) {
      throw new Error(`Input not found for fill("${selector}")`);
    }
  }

  async clickSelector(selector) {
    const box = await this.eval((sel) => {
      const el = document.querySelector(sel);
      if (!el) return null;
      if (el instanceof HTMLElement) {
        el.scrollIntoView({ block: 'center', inline: 'center' });
      }
      const r = el.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) return null;
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    }, selector);
    if (!box) {
      throw new Error(`Element not found or invisible for clickSelector("${selector}")`);
    }
    await this.clickPoint(box.x, box.y);
  }

  async clickButtonByText(textSubstring, { exact = false } = {}) {
    const box = await this.eval(
      (needle, isExact) => {
        const norm = (s) => s.replace(/\s+/g, ' ').trim();
        const candidates = [...document.querySelectorAll('button, [role="button"]')];
        const target = candidates.find((el) => {
          if (el.closest('[inert]')) return false;
          const style = window.getComputedStyle(el);
          if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
          if (el.hasAttribute('disabled')) return false;
          const r = el.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return false;
          const txt = norm(el.textContent ?? '');
          const aria = norm(el.getAttribute('aria-label') ?? '');
          if (isExact) {
            return txt === needle || aria === needle;
          }
          return txt.includes(needle) || aria.includes(needle);
        });
        if (!target) return null;
        if (target instanceof HTMLElement) {
          target.scrollIntoView({ block: 'center', inline: 'center' });
        }
        const r = target.getBoundingClientRect();
        return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      },
      textSubstring,
      exact,
    );
    if (!box) {
      throw new Error(`Clickable button matching "${textSubstring}" not found`);
    }
    await this.clickPoint(box.x, box.y);
  }

  async clickPoint(x, y) {
    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseMoved',
      x,
      y,
      button: 'left',
    });
    await this.send('Input.dispatchMouseEvent', {
      type: 'mousePressed',
      x,
      y,
      button: 'left',
      clickCount: 1,
    });
    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseReleased',
      x,
      y,
      button: 'left',
      clickCount: 1,
    });
  }

  async checkOverflow() {
    return this.eval(() => {
      const doc = document.documentElement;
      const body = document.body;
      return {
        innerWidth: window.innerWidth,
        innerHeight: window.innerHeight,
        scrollWidth: Math.max(doc.scrollWidth, body?.scrollWidth ?? 0),
        scrollHeight: Math.max(doc.scrollHeight, body?.scrollHeight ?? 0),
        overflowX: Math.max(doc.scrollWidth, body?.scrollWidth ?? 0) - window.innerWidth,
        overflowY: Math.max(doc.scrollHeight, body?.scrollHeight ?? 0) - window.innerHeight,
      };
    });
  }

  async screenshot(outputPath) {
    const abs = resolve(outputPath);
    mkdirSync(dirname(abs), { recursive: true });
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' });
    writeFileSync(abs, Buffer.from(data, 'base64'));
    return abs;
  }

  getErrors() {
    return {
      consoleErrors: [...this.consoleErrors],
      pageErrors: [...this.pageErrors],
    };
  }

  clearErrors() {
    this.consoleErrors = [];
    this.pageErrors = [];
  }

  getNetworkRequests() {
    return [...this.networkRequests];
  }

  clearNetworkRequests() {
    this.networkRequests = [];
  }

  async close() {
    try {
      await this.cdp.send('Target.closeTarget', { targetId: this.targetId });
    } catch {
      // Ignore already-closed targets.
    }
    if (this.browserContextId) {
      try {
        await this.cdp.send('Target.disposeBrowserContext', {
          browserContextId: this.browserContextId,
        });
      } catch {
        // Ignore context disposal errors.
      }
    }
  }
}

export async function launchBrowser() {
  const executable = findChromeExecutable();
  const userDataDir = mkdtempSync(join(tmpdir(), 'elder-seals-chrome-'));

  const child = spawn(
    executable,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
      '--autoplay-policy=no-user-gesture-required',
      '--remote-debugging-port=0',
      `--user-data-dir=${userDataDir}`,
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );

  const wsUrl = await new Promise((resolvePromise, rejectPromise) => {
    let stderrBuf = '';
    const timer = setTimeout(() => {
      rejectPromise(new Error(`Timed out waiting for Chrome DevTools endpoint. stderr=${stderrBuf}`));
    }, 15000);

    child.stderr.on('data', (chunk) => {
      stderrBuf += chunk.toString();
      const match = /DevTools listening on (ws:\/\/[^\r\n]+)/.exec(stderrBuf);
      if (match?.[1]) {
        clearTimeout(timer);
        resolvePromise(match[1]);
      }
    });

    child.once('exit', (code) => {
      clearTimeout(timer);
      rejectPromise(new Error(`Chrome exited prematurely with code ${code}: ${stderrBuf}`));
    });
  });

  const ws = await new Promise((resolvePromise, rejectPromise) => {
    const socket = new WebSocket(wsUrl);
    socket.onopen = () => resolvePromise(socket);
    socket.onerror = (err) => rejectPromise(new Error(`WebSocket connect failed: ${String(err)}`));
  });

  const cdp = new CdpConnection(ws);

  return {
    executable,
    async newPage({ width = 1440, height = 900 } = {}) {
      const { browserContextId } = await cdp.send('Target.createBrowserContext', {
        disposeOnDetach: false,
      });
      const { targetId } = await cdp.send('Target.createTarget', {
        url: 'about:blank',
        browserContextId,
        width,
        height,
      });
      const { sessionId } = await cdp.send('Target.attachToTarget', {
        targetId,
        flatten: true,
      });
      const page = new CdpPage(cdp, targetId, sessionId, browserContextId);
      await page.send('Page.enable');
      await page.send('Runtime.enable');
      await page.send('Log.enable');
      await page.send('Network.enable');
      await page.setViewport(width, height);
      return page;
    },
    async close() {
      try {
        await cdp.send('Browser.close');
      } catch {
        // Fallback to process kill.
      }
      cdp.close();
      await new Promise((res) => {
        if (child.exitCode !== null) {
          res();
          return;
        }
        const t = setTimeout(() => {
          try {
            child.kill();
          } catch {
            // Ignore.
          }
          res();
        }, 3000);
        child.once('exit', () => {
          clearTimeout(t);
          res();
        });
      });
      for (let attempt = 0; attempt < 5; attempt += 1) {
        try {
          rmSync(userDataDir, { recursive: true, force: true });
          break;
        } catch {
          await new Promise((r) => setTimeout(r, 200));
        }
      }
    },
  };
}
