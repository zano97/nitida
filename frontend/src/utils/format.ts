/**
 * Formatting helpers shared by the data loading UI.
 * Pure functions, no dependencies.
 */

/** Format bytes as a human-readable string: "1.23 GB", "456 MB", "2.1 KB". */
export function formatBytes(bytes: number, fractionDigits = 2): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  if (bytes >= 1000 * 1024 ** i && i < units.length - 1) i += 1;     // 1 MB rather than 1006 KB
  const value = bytes / Math.pow(1024, i);
  // Integer for bytes; decimal for everything else
  const digits = i === 0 ? 0 : fractionDigits;
  return `${value.toFixed(digits)} ${units[i]}`;
}

/** Format a duration in seconds as "2m 34s", "45s", "1h 12m". */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 1) return "<1s";
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rs = s % 60;
  if (m < 60) return rs === 0 ? `${m}m` : `${m}m ${rs}s`;
  const h = Math.floor(m / 60);
  const rm = m % 60;
  return rm === 0 ? `${h}h` : `${h}h ${rm}m`;
}

/** A moment as "Today, 16:53", "Yesterday, 9:20", "24 Dec, 16:53" or "24 Dec 2025". */
export function formatWhen(iso: string, now = new Date()): string {
  const when = new Date(iso);
  const time = when.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
  const days = (new Date(now).setHours(0, 0, 0, 0) - new Date(when).setHours(0, 0, 0, 0)) / 86_400_000;
  if (Math.round(days) === 0) return `Today, ${time}`;       // rounded: a day can have 23 or 25 hours
  if (Math.round(days) === 1) return `Yesterday, ${time}`;
  const date = when.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
  return when.getFullYear() === now.getFullYear() ? `${date}, ${time}` : `${date} ${when.getFullYear()}`;
}

/** A number with so many decimals. A hair below zero it is 0.00, not -0.00. */
export const fixed = (value: number, digits: number) => value.toFixed(digits).replace(/^-(?=[0.]+$)/, "");

/** R² with four decimals. */
export function formatRSquared(value: number | null | undefined, digits = 4): string {
  return value === null || value === undefined || !Number.isFinite(value) ? "—" : fixed(value, digits);
}

/** Format a transfer speed as "12.3 MB/s", "456 KB/s". */
export function formatSpeed(bytesPerSec: number): string {
  if (!Number.isFinite(bytesPerSec) || bytesPerSec <= 0) return "—";
  return `${formatBytes(bytesPerSec)}/s`;
}
