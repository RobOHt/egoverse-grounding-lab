export function resolveAssetUrl(relativePath: string | null | undefined): string {
  if (!relativePath) return '';
  if (/^https?:\/\//i.test(relativePath) || relativePath.startsWith('data:')) {
    return relativePath;
  }
  const cleaned = relativePath.replace(/^\.?\//, '');
  return `./${cleaned}`;
}

export function fmtPct(ratio: number | null | undefined, digits = 1): string {
  if (ratio === null || ratio === undefined || Number.isNaN(ratio)) return 'n/a';
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function fmtPctAlready(pct: number | null | undefined, digits = 1): string {
  if (pct === null || pct === undefined || Number.isNaN(pct)) return 'n/a';
  return `${pct.toFixed(digits)}%`;
}

export function fmtNum(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'n/a';
  return val.toFixed(digits);
}

export function fmtInt(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'n/a';
  return Math.round(val).toLocaleString('en-US');
}

export function fmtSec(sec: number | null | undefined, digits = 2): string {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return 'n/a';
  return `${sec.toFixed(digits)}s`;
}

export function fmtSigned(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'n/a';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}`;
}

export function humanizeTag(tag: string): string {
  return tag
    .split('_')
    .filter(Boolean)
    .map((part) => {
      const upper = part.toUpperCase();
      if (['OOV', 'DB', 'EOS', 'VLM', 'SLAM', 'ZARR', 'OOB', 'DPO', 'GRPO'].includes(upper)) {
        return upper;
      }
      return part.charAt(0).toUpperCase() + part.slice(1);
    })
    .join(' ');
}
