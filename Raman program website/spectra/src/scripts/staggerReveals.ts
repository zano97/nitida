/**
 * Chat reveal + repro pipeline — both share the same staggered IO pattern.
 */
function staggerOnVisible(
  rootSelector: string,
  childSelector: string,
  threshold = 0.3
): void {
  const wrap = document.querySelector(rootSelector);
  if (!wrap) return;
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          (e.target as HTMLElement).querySelectorAll<HTMLElement>(childSelector).forEach((m) => {
            const d = parseInt(m.dataset.d || '0', 10);
            setTimeout(() => m.classList.add('in'), d);
          });
          io.unobserve(e.target);
        }
      });
    },
    { threshold }
  );
  io.observe(wrap);
}

export function initChatReveal(): void {
  staggerOnVisible('#chat-wrap', '.chat-msg');
}

export function initReproPipeline(): void {
  staggerOnVisible('#repro-wrap', '.repro-step');
}
