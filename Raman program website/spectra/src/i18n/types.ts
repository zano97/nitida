export type Locale = 'it' | 'en';

export type CompareCell = ['no' | 'yes' | 'star', string];
export type CompareRow = [string, CompareCell, CompareCell, CompareCell, CompareCell];

export interface Messages {
  meta: {
    title: string;
    description: string;
    locale: string;
    htmlLang: string;
  };
  nav: {
    features: string;
    numbers: string;
    compare: string;
    pricing: string;
    faq: string;
    cta: string;
    skip: string;
    menuOpen: string;
    menuClose: string;
  };
  hero: {
    eyebrow: string;
    h1: [string, string, string, string];
    sub: string;
    ctaPrimary: string;
    ctaSecondary: string;
    scroll: string;
  };
  marquee: {
    label: string;
    items: string[];
  };
  problem: {
    eyebrow: string;
    titleHtml: string;
    lead: string;
    cards: { h: string; p: string }[];
  };
  features: {
    eyebrow: string;
    titleHtml: string;
    f1: { tag: string; hHtml: string; p: string; lis: string[]; ttl: string; poly: string };
    f2: { tag: string; hHtml: string; p: string; lis: string[]; ttl: string; hint: string };
    f3: { tag: string; hHtml: string; p: string; lis: string[]; ttl: string; time: string };
    f4: {
      tag: string; hHtml: string; p: string; lis: string[]; ttl: string;
      q1: string; a1Html: string;
      q2: string; a2Html: string;
      q3: string; a3: string;
    };
    f5: { tag: string; hHtml: string; p: string; lis: string[]; ttl: string; stepsHtml: string[]; jsonLine: string };
  };
  numbers: {
    eyebrow: string;
    titleHtml: string;
    lead: string;
    cells: { l: string; d: string }[];
    disclaimer: string;
  };
  compare: {
    eyebrow: string;
    titleHtml: string;
    h1: string;
    h3: string;
    rows: CompareRow[];
  };
  pricing: {
    eyebrow: string;
    titleHtml: string;
    lead: string;
    featured: string;
    vat: string;
    t1: { tag: string; h: string; price: string; per: string; p: string; features: string[]; cta: string };
    t2: { tag: string; h: string; price: string; per: string; p: string; features: string[]; cta: string };
    t3: { tag: string; h: string; price: string; per: string; p: string; features: string[]; cta: string };
  };
  faq: {
    eyebrow: string;
    titleHtml: string;
    items: [string, string][];
  };
  cta: {
    hHtml: string;
    p: string;
    primary: string;
    secondary: string;
  };
  footer: {
    tag: string;
    product: string;
    resources: string;
    contacts: string;
    demo: string;
    contact: string;
    waitlist: string;
    copy: string;
    version: string;
    legalDisclaimer: string;
    legal: string;
    privacy: string;
    cookiePolicy: string;
    legalNotice: string;
    myLicense: string;
    download: string;
  };
  download: {
    eyebrow: string;
    titleHtml: string;
    lead: string;
    mac: string;
    windows: string;
    linux: string;
    soon: string;
    soonNote: string;
  };
  legal: {
    privacy: { title: string; meta: string; lead: string };
    cookie: { title: string; meta: string; lead: string };
    legalNotice: { title: string; meta: string; lead: string };
  };
}
