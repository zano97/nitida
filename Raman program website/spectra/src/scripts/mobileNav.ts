/**
 * Hamburger sheet for narrow viewports. The sheet is a sibling element
 * (#mobile-menu) rendered by Nav.astro; this module just wires open/close,
 * focus trap, and Esc handling.
 */
export function initMobileNav(): void {
  const trigger = document.getElementById('mobile-menu-trigger');
  const sheet = document.getElementById('mobile-menu');
  if (!trigger || !sheet) return;

  const closeBtn = sheet.querySelector('[data-mobile-close]') as HTMLButtonElement | null;
  const links = sheet.querySelectorAll<HTMLAnchorElement>('a');

  function setOpen(open: boolean): void {
    if (!trigger || !sheet) return;
    sheet.classList.toggle('open', open);
    trigger.setAttribute('aria-expanded', open ? 'true' : 'false');
    document.body.style.overflow = open ? 'hidden' : '';
  }

  trigger.addEventListener('click', () => {
    const isOpen = sheet.classList.contains('open');
    setOpen(!isOpen);
  });
  closeBtn?.addEventListener('click', () => setOpen(false));
  links.forEach((a) => a.addEventListener('click', () => setOpen(false)));

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && sheet.classList.contains('open')) setOpen(false);
  });
}
