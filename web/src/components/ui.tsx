import React, { useEffect, useState } from 'react';
import { resolveAssetUrl } from '../lib/format';

export type Tone = 'neutral' | 'terracotta' | 'cobalt' | 'amber' | 'teal' | 'violet';

const BADGE_CLASSES: Record<Tone, string> = {
  neutral: 'bg-[#F4F2EC] text-[#3B4250] border-[#DEDAD2]',
  terracotta: 'bg-[#C84B31]/10 text-[#9E3520] border-[#C84B31]/30',
  cobalt: 'bg-[#1D4ED8]/10 text-[#1E40AF] border-[#1D4ED8]/30',
  amber: 'bg-[#B45309]/10 text-[#92400E] border-[#B45309]/30',
  teal: 'bg-[#0F766E]/10 text-[#0F5E58] border-[#0F766E]/30',
  violet: 'bg-[#6D28D9]/10 text-[#5B21B6] border-[#6D28D9]/30',
};

const KPI_ACCENT_CLASSES: Record<Tone, string> = {
  neutral: 'border-t-[#141923]',
  terracotta: 'border-t-[#C84B31]',
  cobalt: 'border-t-[#1D4ED8]',
  amber: 'border-t-[#B45309]',
  teal: 'border-t-[#0F766E]',
  violet: 'border-t-[#6D28D9]',
};

export function Badge({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: React.ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] font-medium leading-tight tracking-tight ${BADGE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function KpiCard({
  label,
  value,
  detail,
  subdetail,
  tone = 'neutral',
}: {
  label: string;
  value: string;
  detail: string;
  subdetail?: string;
  tone?: Tone;
}) {
  return (
    <div
      className={`lab-card border-t-2 ${KPI_ACCENT_CLASSES[tone]} px-4 py-3.5 flex flex-col justify-between gap-1`}
    >
      <div className="text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
        {label}
      </div>
      <div className="lab-mono text-2xl font-semibold tracking-tight text-[#141923] leading-snug">
        {value}
      </div>
      <div className="text-xs text-[#374151] leading-snug">{detail}</div>
      {subdetail && (
        <div className="lab-mono text-[11px] text-[#5A6270] pt-0.5 leading-snug">{subdetail}</div>
      )}
    </div>
  );
}

export function SectionHeader({
  kicker,
  title,
  subtitle,
  rightSlot,
}: {
  kicker: string;
  title: string;
  subtitle?: string;
  rightSlot?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-[#E5E2DC] pb-3 mb-4">
      <div>
        <div className="lab-mono text-[11px] font-medium uppercase tracking-widest text-[#5A6270]">
          {kicker}
        </div>
        <h2 className="text-base sm:text-lg font-semibold text-[#141923] tracking-tight mt-0.5">
          {title}
        </h2>
        {subtitle && <p className="text-xs sm:text-[13px] text-[#5A6270] mt-0.5 max-w-3xl">{subtitle}</p>}
      </div>
      {rightSlot && <div className="flex flex-wrap items-center gap-2 shrink-0">{rightSlot}</div>}
    </div>
  );
}

export function SegmentedControl<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: Array<{ value: T; label: string }>;
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
}) {
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap items-center rounded border border-[#E5E2DC] bg-[#F4F2EC] p-0.5"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={String(opt.value)}
            type="button"
            onClick={() => onChange(opt.value)}
            className={`px-2.5 py-1 text-xs font-medium rounded-[3px] transition-colors cursor-pointer ${
              active
                ? 'bg-[#FFFFFF] text-[#141923] border border-[#D8D4CC]'
                : 'text-[#5A6270] hover:text-[#141923] border border-transparent'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export function KeyframeImage({
  src,
  alt,
  className = 'w-full h-36 object-cover',
  fallbackLabel = 'No RGB keyframe attached',
}: {
  src: string | null | undefined;
  alt: string;
  className?: string;
  fallbackLabel?: string;
}) {
  const [failed, setFailed] = useState(false);
  const resolved = resolveAssetUrl(src);

  useEffect(() => {
    setFailed(false);
  }, [resolved]);

  if (!resolved || failed) {
    return (
      <div
        className={`${className} bg-[#F4F2EC] border border-dashed border-[#D5D1C8] flex flex-col items-center justify-center text-center px-3`}
      >
        <span className="lab-mono text-[11px] font-medium text-[#5A6270]">{fallbackLabel}</span>
      </div>
    );
  }

  return (
    <img
      src={resolved}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(true)}
      className={`${className} bg-[#141923]`}
    />
  );
}
