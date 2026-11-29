import React, { useId } from 'react';

/**
 * The SIAA mark: a network inside a ring, on a navy rounded square.
 * Vector master: SIAA_logo/vector/SIAA_icon_navy.svg (kept outside the repository
 * with the rest of the logo pack); the app icons in desktop-app/build are drawn
 * from the same shapes.
 *
 * Two drawings of one mark. Up to 36 px the fine network would turn to haze, so
 * the compact drawing keeps only its outline, six spokes and the two centres.
 * `size` is the side of the square in CSS pixels.
 */
const NAVY = '#0E2A47';
const TEAL = '#2DD4BF';
const RING = '#3E6B82';

const EDGES: [number, number, number, number][] = [
  [90, 38, 62, 44], [90, 38, 118, 44], [62, 44, 44, 62], [118, 44, 136, 62], [44, 62, 36, 88], [136, 62, 144, 88],
  [36, 88, 46, 114], [144, 88, 134, 114], [46, 114, 68, 130], [134, 114, 112, 130], [68, 130, 90, 122], [112, 130, 90, 122],
  [62, 44, 90, 74], [118, 44, 90, 74], [44, 62, 90, 74], [136, 62, 90, 74], [36, 88, 90, 100], [144, 88, 90, 100],
  [46, 114, 90, 100], [134, 114, 90, 100], [68, 130, 90, 100], [112, 130, 90, 100],
];
const NODES: [number, number][] = [
  [62, 44], [118, 44], [44, 62], [136, 62], [36, 88], [144, 88], [46, 114], [134, 114], [68, 130], [112, 130], [90, 122],
];
const OUTLINE = '90,38 118,44 136,62 144,88 134,114 112,130 90,122 68,130 46,114 36,88 44,62 62,44';
const SPOKES: [number, number, number, number][] = [
  [44, 62, 90, 74], [136, 62, 90, 74], [36, 88, 90, 100], [144, 88, 90, 100], [68, 130, 90, 100], [112, 130, 90, 100],
];

export default function BrandMark({ size = 40, className = '', title }: { size?: number; className?: string; title?: string }) {
  const gradient = useId();
  const compact = size <= 36;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 208 208"
      className={`flex-shrink-0 ${className}`}
      role={title ? 'img' : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
    >
      <rect width="208" height="208" rx="44" fill={NAVY} />
      <g transform="translate(14 14)">
        {compact ? (
          <>
            <circle cx="90" cy="90" r="80" fill="none" stroke={RING} strokeWidth="10" opacity="0.6" />
            <path d="M90 10 A80 80 0 0 1 166 66" fill="none" stroke={TEAL} strokeWidth="10" strokeLinecap="round" />
            <polygon points={OUTLINE} fill="none" stroke={TEAL} strokeWidth="7" strokeLinejoin="round" />
            <g stroke={TEAL} strokeWidth="6" strokeLinecap="round" opacity="0.9">
              {SPOKES.map(([x1, y1, x2, y2]) => <line key={`${x1}-${y1}-${y2}`} x1={x1} y1={y1} x2={x2} y2={y2} />)}
            </g>
            <circle cx="90" cy="74" r="11" fill="#FFFFFF" />
            <circle cx="90" cy="100" r="11" fill="#FFFFFF" />
          </>
        ) : (
          <>
            <defs>
              <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="36" y1="38" x2="144" y2="130">
                <stop offset="0" stopColor={TEAL} />
                <stop offset="1" stopColor="#7FE9DA" />
              </linearGradient>
            </defs>
            <circle cx="90" cy="90" r="82" fill="none" stroke={RING} strokeWidth="5" opacity="0.55" />
            <path d="M90 8 A82 82 0 0 1 168 66" fill="none" stroke={TEAL} strokeWidth="5" strokeLinecap="round" />
            <g stroke={`url(#${gradient})`} strokeWidth="2.2" opacity="0.9" strokeLinecap="round">
              {EDGES.map(([x1, y1, x2, y2]) => <line key={`${x1}-${y1}-${x2}-${y2}`} x1={x1} y1={y1} x2={x2} y2={y2} />)}
            </g>
            <g fill={TEAL}>
              {NODES.map(([cx, cy]) => <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="4" />)}
            </g>
            <circle cx="90" cy="38" r="6.5" fill={TEAL} />
            <circle cx="90" cy="74" r="6" fill="#FFFFFF" />
            <circle cx="90" cy="100" r="6" fill="#FFFFFF" />
          </>
        )}
      </g>
    </svg>
  );
}
