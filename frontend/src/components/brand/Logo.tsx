/* Spectra logo marks — 4 variants, inline SVG, theme-aware. */

type LogoProps = {
  variant?: "a" | "b" | "c" | "d" | "wordmark";
  size?: number;
  withWordmark?: boolean;
  showTag?: boolean;
  className?: string;
  style?: React.CSSProperties;
};

export function Logo({
  variant = "d",
  size = 22,
  withWordmark = true,
  showTag = false,
  className,
  style,
}: LogoProps) {
  const showMark = variant !== "wordmark";
  const showDot = !showMark;

  const marks = {
    a: <MarkA size={size} />,
    b: <MarkB size={size} />,
    c: <MarkC size={size} />,
    d: <MarkD size={size} />,
  } as const;

  return (
    <div className={"flex items-center gap-3 " + (className ?? "")} style={style}>
      {showMark && (
        <div className="flex items-center shrink-0">{marks[variant as "a" | "b" | "c" | "d"]}</div>
      )}
      {withWordmark && (
        <div className="wordmark">
          Spectra{showDot && <span className="dot">.</span>}
          {showTag && <span className="sub">Raman Analysis Suite</span>}
        </div>
      )}
    </div>
  );
}

export function MarkA({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden>
      <rect x="0.75" y="0.75" width="26.5" height="26.5" rx="6" stroke="currentColor" strokeWidth="1.25" opacity="0.22" />
      <path d="M4 19 L9 19 L11 14 L13 19 L15 19" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" opacity="0.55" />
      <path d="M15 19 L16.6 19 L17.8 9 L19 19 L20 19" stroke="var(--accent)" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M20 19 L22 19 L23 15 L24 19" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" opacity="0.55" />
      <line x1="4" y1="21.5" x2="24" y2="21.5" stroke="currentColor" strokeWidth="0.9" opacity="0.25" />
      <line x1="4" y1="21" x2="4" y2="22.5" stroke="currentColor" strokeWidth="0.9" opacity="0.4" />
      <line x1="14" y1="21" x2="14" y2="22.5" stroke="currentColor" strokeWidth="0.9" opacity="0.4" />
      <line x1="24" y1="21" x2="24" y2="22.5" stroke="currentColor" strokeWidth="0.9" opacity="0.4" />
    </svg>
  );
}

export function MarkB({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden>
      <rect x="0.75" y="0.75" width="26.5" height="26.5" rx="6" stroke="currentColor" strokeWidth="1.25" opacity="0.22" />
      <path
        d="M20 9.5 C 17.5 6.8, 10.5 6.8, 9 10 C 7.4 13.8, 11 14.7, 14 15.3 C 17 15.8, 20.6 16.7, 19 20 C 17.5 23.2, 10.5 23.2, 8 20.5"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        fill="none"
      />
      <circle cx="22" cy="9.5" r="1.4" fill="var(--accent)" />
    </svg>
  );
}

export function MarkC({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden>
      <rect x="0.75" y="0.75" width="26.5" height="26.5" rx="6" stroke="currentColor" strokeWidth="1.25" opacity="0.22" />
      <circle cx="14" cy="14" r="9.5" stroke="currentColor" strokeWidth="1" opacity="0.18" />
      <circle cx="14" cy="14" r="7" stroke="currentColor" strokeWidth="1" opacity="0.35" />
      <circle cx="14" cy="14" r="4.3" stroke="currentColor" strokeWidth="1.2" opacity="0.7" />
      <circle cx="14" cy="14" r="1.8" fill="var(--accent)" />
      <line x1="14" y1="3.5" x2="14" y2="24.5" stroke="currentColor" strokeWidth="0.9" opacity="0.25" />
      <line x1="3.5" y1="14" x2="24.5" y2="14" stroke="currentColor" strokeWidth="0.9" opacity="0.25" />
    </svg>
  );
}

export function MarkD({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden>
      <path d="M8 6 L4 14 L8 22" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" fill="none" />
      <path d="M20 6 L24 14 L20 22" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" fill="none" />
      <circle cx="14" cy="14" r="2.2" fill="var(--accent)" />
    </svg>
  );
}
