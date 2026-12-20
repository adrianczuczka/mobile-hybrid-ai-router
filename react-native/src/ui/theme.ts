/**
 * Calm, minimal light and dark design tokens matching iOS HIG and Material 3
 * neutral surfaces, with semantic emerald (verified), amber (pending/unverified),
 * and crimson (privacy-blocked / premise-flip) accents.
 */
import { Platform, useColorScheme, type ColorSchemeName, type TextStyle } from "react-native";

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

  // Crimson – privacy-blocked / premise-flip / error
  dangerBg: string;
  dangerFg: string;
  dangerDot: string;
  dangerBorder: string;

  // Diff lines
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
  textSecondary: "#444B57",
  textTertiary: "#697180",
  border: "#C6CDD9",
  borderSubtle: "#DDE2EC",

  primary: "#1A56DB",
  onPrimary: "#FFFFFF",
  primaryContainer: "#DBE7FF",
  onPrimaryContainer: "#061E4A",

  verifiedBg: "#D5F7E8",
  verifiedFg: "#065F46",
  verifiedDot: "#0D7668",

  pendingBg: "#FFF1C9",
  pendingFg: "#6A4500",
  pendingDot: "#B4690E",
  unverifiedAccent: "#B4690E",

  staleBg: "#FFE5CC",
  staleFg: "#7A3800",

  dangerBg: "#FFDAD6",
  dangerFg: "#410002",
  dangerDot: "#BA1A1A",
  dangerBorder: "#F5B5AE",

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
  textPrimary: "#E3E7EF",
  textSecondary: "#BCC4D2",
  textTertiary: "#8891A0",
  border: "#3A4250",
  borderSubtle: "#28303D",

  primary: "#AEC6FF",
  onPrimary: "#002D6F",
  primaryContainer: "#123F92",
  onPrimaryContainer: "#DBE7FF",

  verifiedBg: "#0E4A39",
  verifiedFg: "#A7F3D0",
  verifiedDot: "#5CE0CE",

  pendingBg: "#533900",
  pendingFg: "#FFDFA0",
  pendingDot: "#FFCA6B",
  unverifiedAccent: "#FFCA6B",

  staleBg: "#5A2B00",
  staleFg: "#FFCC80",

  dangerBg: "#5C1117",
  dangerFg: "#FFDAD6",
  dangerDot: "#FFB4AB",
  dangerBorder: "#8C1D25",

  diffAddedBg: "rgba(14, 74, 57, 0.65)",
  diffAddedFg: "#A7F3D0",
  diffRemovedBg: "rgba(147, 0, 10, 0.55)",
  diffRemovedFg: "#FFDAD6",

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

export const MONO_FONT = Platform.select({
  ios: "Menlo",
  android: "monospace",
  default: "monospace",
});

export interface AppTypography {
  headlineSmall: TextStyle;
  titleMedium: TextStyle;
  titleSmall: TextStyle;
  bodyLarge: TextStyle;
  bodyMedium: TextStyle;
  bodySmall: TextStyle;
  labelLarge: TextStyle;
  labelMedium: TextStyle;
  labelSmall: TextStyle;
  monoSmall: TextStyle;
}

export const TYPOGRAPHY: AppTypography = {
  headlineSmall: {
    fontWeight: "600",
    fontSize: 22,
    lineHeight: 28,
    letterSpacing: -0.2,
  },
  titleMedium: {
    fontWeight: "600",
    fontSize: 17,
    lineHeight: 23,
  },
  titleSmall: {
    fontWeight: "600",
    fontSize: 14,
    lineHeight: 20,
  },
  bodyLarge: {
    fontWeight: "400",
    fontSize: 15.5,
    lineHeight: 23,
  },
  bodyMedium: {
    fontWeight: "400",
    fontSize: 14.5,
    lineHeight: 21,
  },
  bodySmall: {
    fontWeight: "400",
    fontSize: 12.5,
    lineHeight: 18,
  },
  labelLarge: {
    fontWeight: "600",
    fontSize: 13.5,
    lineHeight: 18,
  },
  labelMedium: {
    fontWeight: "500",
    fontSize: 12,
    lineHeight: 16,
  },
  labelSmall: {
    fontWeight: "500",
    fontSize: 11,
    lineHeight: 15,
  },
  monoSmall: {
    fontWeight: "400",
    fontSize: 11.5,
    lineHeight: 16,
    fontFamily: MONO_FONT,
  },
};

export interface AppTheme {
  isDark: boolean;
  colors: AppColors;
  spacing: typeof SPACING;
  radii: typeof RADII;
  typography: AppTypography;
}

export function getTheme(scheme: ColorSchemeName): AppTheme {
  const isDark = scheme === "dark";
  return {
    isDark,
    colors: isDark ? DARK_COLORS : LIGHT_COLORS,
    spacing: SPACING,
    radii: RADII,
    typography: TYPOGRAPHY,
  };
}

export function useAppTheme(): AppTheme {
  const scheme = useColorScheme();
  return getTheme(scheme);
}
