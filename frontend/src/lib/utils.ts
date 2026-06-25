import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function debounce<T extends (...args: any[]) => void>(fn: T, ms: number): T {
  let handle: number | null = null;
  return ((...args: Parameters<T>) => {
    if (handle !== null) window.clearTimeout(handle);
    handle = window.setTimeout(() => fn(...args), ms);
  }) as T;
}
