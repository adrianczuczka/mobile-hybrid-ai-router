/**
 * Calm, minimal light and dark theme hooks bridging platform-independent
 * HIG / Material 3 / WCAG 2.2 tokens to React Native styles.
 */
import { Platform, useColorScheme, type ColorSchemeName, type TextStyle } from "react-native";
import {
  DARK_COLORS,
  LIGHT_COLORS,
  RADII,
  SPACING,
  TOUCH_TARGETS,
  TYPOGRAPHY_TOKENS,
  type AppColors,
} from "./tokens";

export {
  DARK_COLORS,
  LIGHT_COLORS,
  RADII,
  SPACING,
  TOUCH_TARGETS,
  TYPOGRAPHY_TOKENS,
  type AppColors,
};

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
  ...TYPOGRAPHY_TOKENS,
  monoSmall: {
    ...TYPOGRAPHY_TOKENS.monoSmall,
    fontFamily: MONO_FONT,
  },
};

export interface AppTheme {
  isDark: boolean;
  colors: AppColors;
  spacing: typeof SPACING;
  radii: typeof RADII;
  touchTargets: typeof TOUCH_TARGETS;
  typography: AppTypography;
}

export function getTheme(scheme: ColorSchemeName | null | undefined): AppTheme {
  const isDark = scheme === "dark";
  return {
    isDark,
    colors: isDark ? DARK_COLORS : LIGHT_COLORS,
    spacing: SPACING,
    radii: RADII,
    touchTargets: TOUCH_TARGETS,
    typography: TYPOGRAPHY,
  };
}

export function useAppTheme(): AppTheme {
  const scheme = useColorScheme();
  return getTheme(scheme);
}
