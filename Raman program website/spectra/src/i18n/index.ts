import { it } from './it';
import { en } from './en';
import type { Locale, Messages } from './types';

export type { Locale, Messages, CompareCell, CompareRow } from './types';

const dict: Record<Locale, Messages> = { it, en };

export function t(locale: Locale): Messages {
  return dict[locale];
}

export function localePath(locale: Locale, slug = ''): string {
  const clean = slug.replace(/^\/+/, '');
  if (locale === 'it') return '/' + clean;
  return '/en/' + clean;
}

export function altLocale(locale: Locale): Locale {
  return locale === 'it' ? 'en' : 'it';
}

/**
 * Map an in-page anchor to the right page for a locale. Anchors are
 * shared (#features, #pricing, #faq, #cta, #numbers, #compare) — they
 * exist on both /index and /en/index.
 */
export function anchor(locale: Locale, hash: string): string {
  return localePath(locale) + (hash.startsWith('#') ? hash : '#' + hash);
}

/**
 * Slug for a legal page in a given locale. Italian uses /privacy,
 * /cookie-policy, /note-legali; English mirrors with /en/privacy,
 * /en/cookie-policy, /en/legal-notice.
 */
export function legalPath(locale: Locale, page: 'privacy' | 'cookie' | 'legalNotice'): string {
  if (locale === 'it') {
    if (page === 'privacy') return '/privacy';
    if (page === 'cookie') return '/cookie-policy';
    return '/note-legali';
  }
  if (page === 'privacy') return '/en/privacy';
  if (page === 'cookie') return '/en/cookie-policy';
  return '/en/legal-notice';
}

/**
 * Given the current pathname (e.g. "/", "/privacy", "/en/legal-notice"),
 * return the equivalent URL in both locales. Used by the language toggle so
 * that switching from a sub-page lands on the SAME page in the target
 * language, not the home.
 *
 * Most slugs are shared between locales (privacy, cookie-policy). The only
 * mismatched pair is /note-legali (IT) ↔ /legal-notice (EN), handled
 * explicitly below.
 */
export function pageEquivalents(pathname: string): { it: string; en: string } {
  // Normalize: strip /en/ prefix if present, then strip the leading slash.
  let stripped = pathname;
  if (stripped.startsWith('/en/')) stripped = stripped.slice(3);
  else if (stripped === '/en') stripped = '/';
  // Drop trailing slash unless it's the root
  if (stripped.length > 1 && stripped.endsWith('/')) stripped = stripped.slice(0, -1);

  // Mismatched slugs
  if (stripped === '/note-legali' || stripped === '/legal-notice') {
    return { it: '/note-legali', en: '/en/legal-notice' };
  }

  // Default: same slug in both locales
  if (stripped === '/' || stripped === '') {
    return { it: '/', en: '/en/' };
  }
  return { it: stripped, en: '/en' + stripped };
}
