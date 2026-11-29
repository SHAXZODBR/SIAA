/**
 * Pure worklist helpers (no runtime imports, so `npm test` can load them:
 * desktop-app/tests/worklist.test.mjs).
 */
import type { Study } from '../types';

/**
 * Adds the studies the server lists and the worklist does not have yet, newest first, in front
 * of the current list. Studies already shown are left exactly as they are (their state in this
 * session, such as a result in memory, must not be replaced by a restored row).
 */
export function mergeNewStudies(current: Study[], fromServer: Study[]): { studies: Study[]; added: number } {
  const known = new Set(current.map((s) => s.id));
  const seen = new Set<string>();
  const fresh: Study[] = [];
  for (const s of fromServer) {
    if (!s || !s.id || known.has(s.id) || seen.has(s.id)) continue;
    seen.add(s.id);
    fresh.push(s);
  }
  return fresh.length === 0 ? { studies: current, added: 0 } : { studies: [...fresh, ...current], added: fresh.length };
}
