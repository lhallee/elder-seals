import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_GM_PASSPHRASE_HASH,
  DEFAULT_WARD_PASSPHRASE_HASH,
} from '../../src/auth/wardGate';

function sha256Native(input: string): string {
  return createHash('sha256').update(input).digest('hex');
}

/**
 * Legacy retired Ward Gate digest (kept as a one-way SHA-256 hash only so
 * neither current, GM, nor retired plaintext passphrases ever appear in tests).
 */
const LEGACY_WARD_HASH = '19542b1046e1b95a001975b11093d07d136828c1ed4530e56d69f69fa51172b4';

const FORBIDDEN_DIGESTS = new Set<string>([
  DEFAULT_WARD_PASSPHRASE_HASH.toLowerCase(),
  DEFAULT_GM_PASSPHRASE_HASH.toLowerCase(),
  LEGACY_WARD_HASH,
]);

const REPO_ROOT = resolve('.');
const SCAN_TARGETS = ['src', 'dist', 'docs', 'tests', 'scripts', 'public/ai', 'rl', 'rl_catan', '.github', 'README.md'] as const;
const SKIP_DIRS = new Set(['node_modules', '.git', 'checkpoints', '__pycache__', '.venv', '.numba_cache', 'traces']);
const TEXT_EXTENSIONS = new Set([
  '.ts',
  '.tsx',
  '.js',
  '.mjs',
  '.cjs',
  '.py',
  '.css',
  '.html',
  '.json',
  '.md',
  '.yml',
  '.yaml',
  '.svg',
]);

function collectFiles(targetPath: string, out: string[]): void {
  if (!existsSync(targetPath)) return;
  if (targetPath.endsWith('README.md')) {
    out.push(targetPath);
    return;
  }
  const entries = readdirSync(targetPath, { withFileTypes: true });
  for (const entry of entries) {
    const full = join(targetPath, entry.name);
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue;
      collectFiles(full, out);
    } else if (entry.isFile()) {
      const dot = entry.name.lastIndexOf('.');
      const ext = dot >= 0 ? entry.name.slice(dot).toLowerCase() : '';
      if (TEXT_EXTENSIONS.has(ext)) {
        out.push(full);
      }
    }
  }
}

describe('Public-Repo Security & Isolation Hygiene', () => {
  it('stores Ward Gate and Keeper/GM defaults strictly as 64-char hex SHA-256 digests', () => {
    expect(DEFAULT_WARD_PASSPHRASE_HASH).toMatch(/^[0-9a-f]{64}$/);
    expect(DEFAULT_GM_PASSPHRASE_HASH).toMatch(/^[0-9a-f]{64}$/);
    expect(DEFAULT_GM_PASSPHRASE_HASH).not.toBe(DEFAULT_WARD_PASSPHRASE_HASH);
  });

  it('contains zero plaintext Ward/GM/retired passphrases and zero private workspace paths', () => {
    const files: string[] = [];
    for (const rel of SCAN_TARGETS) {
      collectFiles(join(REPO_ROOT, rel), files);
    }
    expect(files.length).toBeGreaterThan(10);

    const envWard = process.env.ELDER_SEALS_WARD_PASS?.trim().toLowerCase() ?? '';
    const envGm = process.env.ELDER_SEALS_GM_PASS?.trim().toLowerCase() ?? '';
    const privateWorkspaceRe = new RegExp(['c:', '[\\\\/]', 'w', 's'].join(''), 'i');
    const tokenRe = /[A-Za-z0-9][A-Za-z0-9_-]{5,39}/g;

    const leaks: string[] = [];
    const safeTokens = new Set<string>();
    const numericOnlyRe = /^\d+$/;

    for (const file of files) {
      const content = readFileSync(file, 'utf8');
      const lowerContent = content.toLowerCase();

      if (privateWorkspaceRe.test(content)) {
        leaks.push(`Private workspace path reference found in ${file}`);
      }

      if (envWard.length >= 4 && lowerContent.includes(envWard)) {
        leaks.push(`ELDER_SEALS_WARD_PASS plaintext found in ${file}`);
      }

      if (envGm.length >= 4 && lowerContent.includes(envGm)) {
        leaks.push(`ELDER_SEALS_GM_PASS plaintext found in ${file}`);
      }

      const isWinnableSeedsJson =
        file.endsWith('winnable_seeds.json') || file.endsWith('winnable_seeds_v2.json');
      const seenInFile = new Set<string>();
      let match: RegExpExecArray | null;
      tokenRe.lastIndex = 0;
      while ((match = tokenRe.exec(content)) !== null) {
        const raw = match[0];
        if (isWinnableSeedsJson && numericOnlyRe.test(raw)) continue;
        if (safeTokens.has(raw) || seenInFile.has(raw)) continue;
        seenInFile.add(raw);

        const lower = raw.toLowerCase();
        const upper = raw.toUpperCase();
        if (
          FORBIDDEN_DIGESTS.has(sha256Native(raw)) ||
          FORBIDDEN_DIGESTS.has(sha256Native(lower)) ||
          FORBIDDEN_DIGESTS.has(sha256Native(upper))
        ) {
          leaks.push(`Plaintext passphrase token matched forbidden SHA-256 digest in ${file}`);
        } else {
          safeTokens.add(raw);
          safeTokens.add(lower);
          safeTokens.add(upper);
        }
      }
    }

    expect(leaks).toEqual([]);
  });
});
