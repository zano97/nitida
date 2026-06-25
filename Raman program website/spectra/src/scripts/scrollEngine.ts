import { clamp, ease, fmtOklch, lerp, lerpTone, smoothstep, type Tone3 } from './utils';
import { renderHero } from './heroSpectrum';

interface SectionTone {
  bg: Tone3;
  bgElev: Tone3;
  ink: Tone3;
  inkM: Tone3;
  aurI: number;
}

const SECTION_TONES: Record<string, SectionTone> = {
  hero:     { bg: [0.975, 0.008, 85],  bgElev: [0.995, 0.004, 85], ink: [0.06, 0.005, 260], inkM: [0.42, 0.012, 260], aurI: 1.0 },
  marquee:  { bg: [0.965, 0.010, 85],  bgElev: [0.99,  0.004, 85], ink: [0.06, 0.005, 260], inkM: [0.42, 0.012, 260], aurI: 0.8 },
  problem:  { bg: [0.952, 0.012, 80],  bgElev: [0.985, 0.006, 80], ink: [0.07, 0.005, 260], inkM: [0.42, 0.012, 260], aurI: 0.7 },
  features: { bg: [0.965, 0.010, 78],  bgElev: [0.99,  0.005, 78], ink: [0.07, 0.005, 260], inkM: [0.40, 0.012, 260], aurI: 0.85 },
  numbers:  { bg: [0.94,  0.014, 70],  bgElev: [0.985, 0.006, 70], ink: [0.08, 0.006, 260], inkM: [0.40, 0.012, 260], aurI: 1.05 },
  compare:  { bg: [0.92,  0.016, 60],  bgElev: [0.98,  0.008, 60], ink: [0.08, 0.006, 260], inkM: [0.40, 0.012, 260], aurI: 1.25 },
  pricing:  { bg: [0.16,  0.012, 260], bgElev: [0.20, 0.014, 260], ink: [0.95, 0.010, 85],  inkM: [0.72, 0.020, 85],  aurI: 1.5 },
  faq:      { bg: [0.94,  0.012, 60],  bgElev: [0.98,  0.006, 60], ink: [0.07, 0.006, 260], inkM: [0.42, 0.012, 260], aurI: 0.9 },
  cta:      { bg: [0.97,  0.010, 60],  bgElev: [0.99,  0.004, 80], ink: [0.06, 0.005, 260], inkM: [0.42, 0.012, 260], aurI: 1.1 },
  footer:   { bg: [0.93,  0.012, 70],  bgElev: [0.97,  0.006, 70], ink: [0.07, 0.005, 260], inkM: [0.45, 0.012, 260], aurI: 0.6 },
};

/**
 * Per-section blend-start: the fraction (0..1) of a section that must be
 * scrolled before its colors begin tweening into the next section. Default
 * is 0.55. Sections whose readability would suffer from an early transition
 * (compare table, numbers grid going dark, etc.) push it later.
 *
 * `compare → pricing` is the most extreme jump (light → dark inversion of
 * ink). The table needs to stay readable until the user has nearly scrolled
 * past it, so we delay the blend to 0.92 of the section.
 */
const BLEND_START_DEFAULT = 0.55;
const BLEND_STARTS: Record<string, number> = {
  compare: 0.92,
};

const MARQUEE_TARGET = -0.55;
const MARQUEE_IDLE_DELAY = 280;

export function initScrollEngine(): void {
  const root = document.documentElement;
  const navEl = document.getElementById('nav');
  const heroInner = document.getElementById('hero-inner');
  const marqueeTrack = document.getElementById('marquee-track');
  const sections = Array.from(document.querySelectorAll<HTMLElement>('[data-section]'));

  if (sections.length === 0) return;

  function getActiveTones(scrollY: number, vh: number) {
    const cy = scrollY + vh * 0.5;
    let active: HTMLElement = sections[0]!;
    let next: HTMLElement = sections[0]!;
    let blend = 0;
    for (let i = 0; i < sections.length; i++) {
      const s = sections[i]!;
      const top = s.offsetTop;
      const bot = top + s.offsetHeight;
      if (cy >= top && cy <= bot) {
        active = s;
        const local = (cy - top) / s.offsetHeight;
        const sectionName = s.dataset.section ?? '';
        const blendStart = BLEND_STARTS[sectionName] ?? BLEND_START_DEFAULT;
        if (local > blendStart && i < sections.length - 1) {
          next = sections[i + 1]!;
          blend = smoothstep((local - blendStart) / (1 - blendStart));
        } else {
          next = s;
          blend = 0;
        }
        break;
      }
      if (cy < top) {
        active = s;
        next = s;
        blend = 0;
        break;
      }
    }
    return {
      active: active.dataset.section ?? 'hero',
      next: next.dataset.section ?? 'hero',
      blend,
    };
  }

  let ticking = false;
  let lastY = 0;
  let velocity = 0;
  let marqueePos = 0;
  let lastScrollTime = 0;
  let marqueeSpeed = 0;

  function onScroll() {
    lastScrollTime = performance.now();
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(updateScroll);
  }

  function updateScroll() {
    const y = window.scrollY;
    const vh = window.innerHeight;
    const docH = document.documentElement.scrollHeight - vh;
    const progress = clamp(y / Math.max(docH, 1), 0, 1);

    const dy = y - lastY;
    lastY = y;
    velocity = velocity * 0.85 + dy * 0.15;

    root.style.setProperty('--scroll-y', y + 'px');
    root.style.setProperty('--scroll-progress', String(progress));

    if (navEl) navEl.classList.toggle('scrolled', y > 40);

    const { active, next, blend } = getActiveTones(y, vh);
    const A = SECTION_TONES[active] || SECTION_TONES.hero!;
    const B = SECTION_TONES[next] || A;

    const bg = lerpTone(A.bg, B.bg, blend);
    const bgElev = lerpTone(A.bgElev, B.bgElev, blend);
    const ink = lerpTone(A.ink, B.ink, blend);
    const inkM = lerpTone(A.inkM, B.inkM, blend);
    const aurI = lerp(A.aurI, B.aurI, blend);

    root.style.setProperty('--bg', fmtOklch(bg));
    root.style.setProperty('--bg-elev', fmtOklch(bgElev));
    root.style.setProperty('--ink', fmtOklch(ink));
    root.style.setProperty('--ink-2', fmtOklch([Math.min(1, ink[0] + 0.05), ink[1], ink[2]]));
    root.style.setProperty('--ink-muted', fmtOklch(inkM));
    root.style.setProperty('--ink-dim', fmtOklch([Math.min(1, inkM[0] + 0.18), inkM[1], inkM[2]]));
    root.style.setProperty('--line', fmtOklch([clamp(bg[0] - 0.075, 0, 1), bg[1], bg[2]]));
    root.style.setProperty('--line-strong', fmtOklch([clamp(bg[0] - 0.16, 0, 1), bg[1], bg[2]]));

    if (active === 'pricing' && blend < 0.3) {
      root.style.setProperty('--ink', fmtOklch([0.96, 0.01, 85]));
      root.style.setProperty('--ink-2', fmtOklch([0.92, 0.015, 85]));
      root.style.setProperty('--ink-muted', fmtOklch([0.72, 0.02, 85]));
      root.style.setProperty('--ink-dim', fmtOklch([0.55, 0.015, 85]));
      root.style.setProperty('--line', fmtOklch([0.30, 0.018, 260]));
      root.style.setProperty('--line-strong', fmtOklch([0.45, 0.018, 260]));
    }

    // Aurora orbital motion
    const ax1 = 12 + Math.sin(progress * 6.28 + 0.0) * 18;
    const ay1 = 10 + progress * 30 + Math.cos(progress * 4.2) * 8;
    const ax2 = 88 - Math.sin(progress * 5.4 + 1.0) * 14;
    const ay2 = 22 + Math.cos(progress * 5.8) * 14;
    const ax3 = 65 + Math.sin(progress * 4.6 + 2.0) * 16;
    const ay3 = 92 - progress * 40 + Math.sin(progress * 4.0) * 10;
    const ax4 = 6 + Math.cos(progress * 5.2 + 3.0) * 12;
    const ay4 = 88 - progress * 50;

    root.style.setProperty('--aur-x1', ax1 + '%');
    root.style.setProperty('--aur-y1', ay1 + '%');
    root.style.setProperty('--aur-x2', ax2 + '%');
    root.style.setProperty('--aur-y2', ay2 + '%');
    root.style.setProperty('--aur-x3', ax3 + '%');
    root.style.setProperty('--aur-y3', ay3 + '%');
    root.style.setProperty('--aur-x4', ax4 + '%');
    root.style.setProperty('--aur-y4', ay4 + '%');

    root.style.setProperty('--aur-i1', (0.55 * aurI).toFixed(2));
    root.style.setProperty('--aur-i2', (0.42 * aurI).toFixed(2));
    root.style.setProperty('--aur-i3', (0.30 * aurI).toFixed(2));
    root.style.setProperty('--aur-i4', (0.22 * aurI).toFixed(2));

    // Hero parallax + spectrum amplitude
    if (y < vh * 1.2 && heroInner) {
      const t = clamp(y / vh, 0, 1);
      heroInner.style.transform = `translateY(${t * -90}px)`;
      heroInner.style.opacity = String(1 - t * 0.7);
      const amp = 1 + Math.min(t, 0.5) * 1.8 - Math.max(0, t - 0.6) * 0.8;
      const stretch = 1 + Math.min(t, 0.5) * 0.18;
      renderHero(clamp(amp, 0.55, 2.6), stretch);
    }

    // Numbers — counters tied to scroll position
    const numbersSection = document.querySelector<HTMLElement>('[data-section="numbers"]');
    if (numbersSection) {
      const top = numbersSection.offsetTop;
      const h = numbersSection.offsetHeight;
      const center = y + vh * 0.6;
      const localT = clamp((center - top) / (h * 0.7), 0, 1);
      const eT = ease(localT);
      document.querySelectorAll<HTMLElement>('[data-counter]').forEach((el) => {
        const target = parseFloat(el.dataset.counter ?? '0');
        const suffix = el.dataset.suffix || '';
        const v = Math.round(target * eT);
        if (suffix) el.innerHTML = v + '<span class="u">' + suffix + '</span>';
        else el.textContent = String(v);
      });
    }

    ticking = false;
  }

  function tick() {
    const now = performance.now();
    const stillFor = now - lastScrollTime;
    const target = stillFor > MARQUEE_IDLE_DELAY ? MARQUEE_TARGET : 0;
    marqueeSpeed += (target - marqueeSpeed) * 0.06;
    if (marqueeTrack && Math.abs(marqueeSpeed) > 0.01) {
      marqueePos += marqueeSpeed;
      const w = marqueeTrack.scrollWidth / 2;
      if (w > 0) {
        if (marqueePos <= -w) marqueePos += w;
        if (marqueePos > 0) marqueePos -= w;
        marqueeTrack.style.transform = `translateX(${marqueePos}px)`;
      }
    }
    velocity *= 0.92;
    requestAnimationFrame(tick);
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', updateScroll);
  requestAnimationFrame(tick);
  updateScroll();
}
