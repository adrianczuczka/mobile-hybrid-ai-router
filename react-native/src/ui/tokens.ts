/**
 * Platform-independent HIG, Material 3, and WCAG 2.2 AA design tokens.
 *
 * Kept free of `react-native` imports so Node.js unit tests can directly verify
 * typography floors, line-height ratios, touch targets, and sRGB contrast ratios
 * against the exact production palette.
 */

export interface AppColors {
  background: string;
  surfaceLowest: string;
  surfaceLow: string;
  surface: string;
  surfaceHigh: string;
  surfaceHighest: string;
  textPrimary: string;
  textSecondary: string;
  textTertiary: string;
  border: string;
  borderSubtle: string;

  primary: string;
  onPrimary: string;
  primaryContainer: string;
  onPrimaryContainer: string;

  // Emerald – verified / online / local-complete
  verifiedBg: string;
  verifiedFg: string;
  verifiedDot: string;

  // Amber – pending check / unverified memory / offline
  pendingBg: string;
  pendingFg: string;
  pendingDot: string;
  unverifiedAccent: string;

  // Deep amber – >24h TTL stale badge
  staleBg: string;
  staleFg: string;

  // Crimson – privacy-blocked / premise-flip / destructive action
  dangerBg: string;
  dangerFg: string;
  dangerDot: string;
  dangerBorder: string;

  // Diff lines (solid opaque surfaces for deterministic WCAG AA contrast)
  diffAddedBg: string;
  diffAddedFg: string;
  diffRemovedBg: string;
  diffRemovedFg: string;

  // Overlay scrim for bottom sheets and dialogs
  scrim: string;
}

export const LIGHT_COLORS: AppColors = {
  background: "#F7F9FC",
  surfaceLowest: "#FFFFFF",
  surfaceLow: "#F1F5FA",
  surface: "#EBEEF5",
  surfaceHigh: "#E5E9F2",
  surfaceHighest: "#DEE3EE",
  textPrimary: "#151921",
  textSecondary: "#3E4552",
  textTertiary: "#4E5665",
  border: "#768091",
  borderSubtle: "#D5DCE8",

  primary: "#1A56DB",
  onPrimary: "#FFFFFF",
  primaryContainer: "#DBE7FF",
  onPrimaryContainer: "#061E4A",

  verifiedBg: "#D5F7E8",
  verifiedFg: "#065F46",
  verifiedDot: "#0D7668",

  pendingBg: "#FFF1C9",
  pendingFg: "#6A4500",
  pendingDot: "#A15C07",
  unverifiedAccent: "#A15C07",

  staleBg: "#FFE5CC",
  staleFg: "#7A3800",

  dangerBg: "#FFDAD6",
  dangerFg: "#5A080C",
  dangerDot: "#B31919",
  dangerBorder: "#BA1A1A",

  diffAddedBg: "#D5F7E8",
  diffAddedFg: "#065F46",
  diffRemovedBg: "#FFDAD6",
  diffRemovedFg: "#7A1111",

  scrim: "rgba(15, 19, 25, 0.42)",
};

export const DARK_COLORS: AppColors = {
  background: "#0F1319",
  surfaceLowest: "#0A0D12",
  surfaceLow: "#161B23",
  surface: "#1B212B",
  surfaceHigh: "#232A36",
  surfaceHighest: "#2D3544",
  textPrimary: "#E9EDF5",
  textSecondary: "#C5CDDB",
  textTertiary: "#A5B0C2",
  border: "#687387",
  borderSubtle: "#2A3240",

  primary: "#AEC6FF",
  onPrimary: "#002A66",
  primaryContainer: "#123F92",
  onPrimaryContainer: "#E4EEFF",

  verifiedBg: "#0E4A39",
  verifiedFg: "#B8F7DC",
  verifiedDot: "#5CE0CE",

  pendingBg: "#533900",
  pendingFg: "#FFE5B0",
  pendingDot: "#FFCA6B",
  unverifiedAccent: "#FFCA6B",

  staleBg: "#5A2B00",
  staleFg: "#FFD699",

  dangerBg: "#5C1117",
  dangerFg: "#FFE2DF",
  dangerDot: "#FFB4AB",
  dangerBorder: "#E05A5A",

  diffAddedBg: "#0D3D2F",
  diffAddedFg: "#B8F7DC",
  diffRemovedBg: "#4F1218",
  diffRemovedFg: "#FFE2DF",

  scrim: "rgba(0, 0, 0, 0.62)",
};

export const SPACING = {
  xxs: 4,
  xs: 6,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 20,
  xxl: 24,
} as const;

export const RADII = {
  xs: 6,
  sm: 10,
  md: 14,
  lg: 18,
  xl: 24,
  pill: 999,
} as const;

/**
 * Interactive touch-target baselines aligned with Apple HIG (44 pt) and Material 3 (48 dp).
 */
export const TOUCH_TARGETS = {
  /** Minimum height/width for buttons, icon buttons, and chips (HIG 44 pt). */
  minSize: 44,
  /** Primary action buttons and text inputs (Material 3 48 dp). */
  comfortableSize: 48,
  /** Hit-slop padding for compact inline chips so their hit area stays >= 48 dp. */
  compactHitSlop: { top: 8, bottom: 8, left: 6, right: 6 } as const,
} as const;

export interface TypographyToken {
  fontWeight: "400" | "500" | "600" | "700";
  fontSize: number;
  lineHeight: number;
  letterSpacing?: number;
}

export interface TypographyScaleTokens {
  headlineSmall: TypographyToken;
  titleMedium: TypographyToken;
  titleSmall: TypographyToken;
  bodyLarge: TypographyToken;
  bodyMedium: TypographyToken;
  bodySmall: TypographyToken;
  labelLarge: TypographyToken;
  labelMedium: TypographyToken;
  labelSmall: TypographyToken;
  monoSmall: TypographyToken;
}

/**
 * Mobile typography scale aligned with Apple HIG (17 pt Body / 15 pt Subhead / 13 pt Footnote)
 * and Material 3 (24 sp Headline Small / 16-17 sp Body Large / 14 sp Label Large).
 * Floor for readable UI text is 13 pt; system font scaling remains enabled everywhere.
 */
export const TYPOGRAPHY_TOKENS: TypographyScaleTokens = {
  headlineSmall: {
    fontWeight: "600",
    fontSize: 24,
    lineHeight: 32,
    letterSpacing: -0.25,
  },
  titleMedium: {
    fontWeight: "600",
    fontSize: 19,
    lineHeight: 25,
    letterSpacing: -0.1,
  },
  titleSmall: {
    fontWeight: "600",
    fontSize: 16,
    lineHeight: 22,
  },
  bodyLarge: {
    fontWeight: "400",
    fontSize: 17,
    lineHeight: 25,
  },
  bodyMedium: {
    fontWeight: "400",
    fontSize: 15,
    lineHeight: 22,
  },
  bodySmall: {
    fontWeight: "400",
    fontSize: 14,
    lineHeight: 20,
  },
  labelLarge: {
    fontWeight: "600",
    fontSize: 15,
    lineHeight: 20,
  },
  labelMedium: {
    fontWeight: "500",
    fontSize: 14,
    lineHeight: 19,
  },
  labelSmall: {
    fontWeight: "500",
    fontSize: 13,
    lineHeight: 18,
  },
  monoSmall: {
    fontWeight: "400",
    fontSize: 13.5,
    lineHeight: 20,
  },
};
