import { initHeroSpectrum } from './heroSpectrum';
import { initScrollEngine } from './scrollEngine';
import { initRevealObservers } from './revealObservers';
import { initBaselineToggle } from './baselineToggle';
import { initPeakFit } from './peakFit';
import { initHeatmap } from './heatmap';
import { initChatReveal, initReproPipeline } from './staggerReveals';
import { initMobileNav } from './mobileNav';

const getLang = (): 'it' | 'en' =>
  (document.documentElement.lang === 'en' ? 'en' : 'it');

initHeroSpectrum();
initScrollEngine();
initRevealObservers();
initBaselineToggle(getLang);
initPeakFit(getLang);
initHeatmap();
initChatReveal();
initReproPipeline();
initMobileNav();
