import { Link } from "react-router-dom";

export function LogoMark({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
      <rect width="28" height="28" rx="8" fill="#15171C" />
      <path
        d="M9 18V11.5a1.5 1.5 0 0 1 3 0V16m0-6.5V9a1.5 1.5 0 0 1 3 0v7m0-5.5a1.5 1.5 0 0 1 3 0V17a4 4 0 0 1-4 4h-1.5A4.5 4.5 0 0 1 9 18"
        fill="none" stroke="#F5F4EF" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"
      />
    </svg>
  );
}

export function Logo({ to = "/" }: { to?: string }) {
  return (
    <Link to={to} className="logo" aria-label="Signa home">
      <LogoMark />
      Signa
    </Link>
  );
}
