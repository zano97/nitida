export function initRevealObservers(): void {
  // Generic reveal-up / reveal-stagger
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add('in');
          io.unobserve(e.target);
        }
      });
    },
    { threshold: 0.18, rootMargin: '0px 0px -60px 0px' }
  );
  document.querySelectorAll('.reveal-up, .reveal-stagger').forEach((el) => io.observe(el));

  // Problem cards stagger
  const probIO = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          const cards = e.target.querySelectorAll('.problem-card');
          cards.forEach((c, i) => setTimeout(() => c.classList.add('in'), i * 120));
          probIO.unobserve(e.target);
        }
      });
    },
    { threshold: 0.3 }
  );
  const pc = document.querySelector('.problem-cards');
  if (pc) probIO.observe(pc);

  // Hero reveal on load (mirrors original timing)
  window.addEventListener('load', () => {
    document.querySelectorAll<HTMLElement>('.hero h1 .reveal').forEach((el) => {
      const d = parseInt(el.dataset.d || '0', 10);
      setTimeout(() => el.classList.add('in'), d);
    });
    setTimeout(() => document.querySelector('.hero-sub')?.classList.add('in'), 800);
    setTimeout(() => document.querySelector('.hero-ctas')?.classList.add('in'), 1000);
  });
}
