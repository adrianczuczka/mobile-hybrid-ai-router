/**
 * Reusable React Native UI primitives enforcing Apple HIG, Material 3, and
 * WCAG 2.2 AA across all screens:
 *
 * - `AppText`: requires a semantic `theme.typography` variant and keeps system
 *   font scaling permanently enabled.
 * - `AppButton` / `AppIconButton`: enforces `44/48` touch targets, accessible
 *   roles/labels/states, and WCAG AA contrast in light and dark themes.
 * - `AppChip`: enforces `44` standard / `36 + hitSlop` (`>= 48`) compact touch
 *   targets and multi-line wrapping under scaled fonts.
 * - `AppInput`: enforces `minHeight: 48`, WCAG 1.4.11 (`>= 3:1`) control borders,
 *   and required `accessibilityLabel`.
 */
import React from "react";
import {
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
  type AccessibilityRole,
  type StyleProp,
  type TextInputProps,
  type TextProps,
  type TextStyle,
  type ViewStyle,
} from "react-native";
import { TOUCH_TARGETS, useAppTheme, type AppTheme, type AppTypography } from "./theme";

// ---------------------------------------------------------------------------
// AppText
// ---------------------------------------------------------------------------

export interface AppTextProps extends Omit<TextProps, "allowFontScaling"> {
  variant?: keyof AppTypography;
  color?: string;
  weight?: "400" | "500" | "600" | "700";
}

export function AppText({
  variant = "bodyMedium",
  color,
  weight,
  style,
  children,
  ...rest
}: AppTextProps): React.JSX.Element {
  const theme = useAppTheme();
  return (
    <Text
      {...rest}
      style={[
        theme.typography[variant],
        { color: color ?? theme.colors.textPrimary },
        weight ? { fontWeight: weight } : null,
        style,
      ]}
    >
      {children}
    </Text>
  );
}

// ---------------------------------------------------------------------------
// AppButton
// ---------------------------------------------------------------------------

export type AppButtonVariant =
  | "primary"
  | "tonal"
  | "outline"
  | "surface"
  | "ghost"
  | "dangerSolid"
  | "dangerOutline"
  | "dangerText";

export interface AppButtonProps {
  label: string;
  onPress: () => void;
  variant?: AppButtonVariant;
  shape?: "rounded" | "pill";
  disabled?: boolean;
  accessibilityLabel?: string;
  textColor?: string;
  style?: StyleProp<ViewStyle>;
}

function resolveButtonStyles(
  variant: AppButtonVariant,
  disabled: boolean,
  theme: AppTheme,
): {
  container: ViewStyle;
  labelVariant: keyof AppTypography;
  labelColor: string;
} {
  switch (variant) {
    case "primary":
      return {
        container: {
          minHeight: TOUCH_TARGETS.comfortableSize,
          paddingHorizontal: 18,
          paddingVertical: 12,
          backgroundColor: disabled
            ? theme.colors.surfaceHighest
            : theme.colors.primary,
        },
        labelVariant: "labelLarge",
        labelColor: disabled ? theme.colors.textTertiary : theme.colors.onPrimary,
      };
    case "tonal":
      return {
        container: {
          minHeight: TOUCH_TARGETS.comfortableSize,
          paddingHorizontal: 22,
          paddingVertical: 12,
          backgroundColor: disabled
            ? theme.colors.surfaceHighest
            : theme.colors.primaryContainer,
        },
        labelVariant: "labelLarge",
        labelColor: disabled
          ? theme.colors.textTertiary
          : theme.colors.onPrimaryContainer,
      };
    case "outline":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          paddingHorizontal: 14,
          paddingVertical: 10,
          borderWidth: 1,
          borderColor: theme.colors.border,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.textPrimary,
      };
    case "surface":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          paddingHorizontal: 14,
          paddingVertical: 10,
          backgroundColor: theme.colors.surfaceLow,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.textPrimary,
      };
    case "ghost":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          minWidth: TOUCH_TARGETS.minSize,
          paddingHorizontal: 12,
          paddingVertical: 8,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.textSecondary,
      };
    case "dangerSolid":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          paddingHorizontal: 14,
          paddingVertical: 10,
          backgroundColor: theme.colors.dangerFg,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.dangerBg,
      };
    case "dangerOutline":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          paddingHorizontal: 14,
          paddingVertical: 10,
          borderWidth: 1,
          borderColor: theme.colors.dangerFg,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.dangerFg,
      };
    case "dangerText":
      return {
        container: {
          minHeight: TOUCH_TARGETS.minSize,
          paddingHorizontal: 14,
          paddingVertical: 10,
          opacity: disabled ? 0.5 : 1,
        },
        labelVariant: "labelMedium",
        labelColor: theme.colors.dangerDot,
      };
  }
}

export function AppButton({
  label,
  onPress,
  variant = "outline",
  shape = "rounded",
  disabled = false,
  accessibilityLabel,
  textColor,
  style,
}: AppButtonProps): React.JSX.Element {
  const theme = useAppTheme();
  const resolved = resolveButtonStyles(variant, disabled, theme);
  const borderRadius = shape === "pill" ? theme.radii.pill : theme.radii.sm;

  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel ?? label}
      accessibilityState={{ disabled }}
      style={({ pressed }) => [
        styles.centeredRow,
        resolved.container,
        { borderRadius },
        pressed && !disabled ? styles.pressed : null,
        style,
      ]}
    >
      <Text
        style={[
          theme.typography[resolved.labelVariant],
          { color: textColor ?? resolved.labelColor },
        ]}
      >
        {label}
      </Text>
    </Pressable>
  );
}

// ---------------------------------------------------------------------------
// AppIconButton
// ---------------------------------------------------------------------------

export interface AppIconButtonProps {
  icon: string;
  onPress: () => void;
  accessibilityLabel: string;
  size?: "min" | "comfortable";
  backgroundColor?: string;
  iconColor?: string;
  disabled?: boolean;
  style?: StyleProp<ViewStyle>;
}

export function AppIconButton({
  icon,
  onPress,
  accessibilityLabel,
  size = "min",
  backgroundColor,
  iconColor,
  disabled = false,
  style,
}: AppIconButtonProps): React.JSX.Element {
  const theme = useAppTheme();
  const dim =
    size === "comfortable"
      ? TOUCH_TARGETS.comfortableSize
      : TOUCH_TARGETS.minSize;

  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      hitSlop={TOUCH_TARGETS.compactHitSlop}
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel}
      accessibilityState={{ disabled }}
      style={({ pressed }) => [
        styles.centeredRow,
        {
          width: dim,
          height: dim,
          borderRadius: dim / 2,
          backgroundColor: backgroundColor ?? theme.colors.surfaceHigh,
        },
        pressed && !disabled ? styles.pressed : null,
        style,
      ]}
    >
      <Text
        style={[
          theme.typography.titleMedium,
          { color: iconColor ?? theme.colors.textPrimary },
        ]}
      >
        {icon}
      </Text>
    </Pressable>
  );
}

// ---------------------------------------------------------------------------
// AppChip
// ---------------------------------------------------------------------------

export type AppChipTone =
  | "neutral"
  | "surface"
  | "primary"
  | "verified"
  | "pending"
  | "stale"
  | "danger";

export interface AppChipProps {
  label: string;
  onPress?: () => void;
  tone?: AppChipTone;
  size?: "standard" | "compact";
  selected?: boolean;
  bordered?: boolean;
  leadingDotColor?: string;
  labelVariant?: keyof AppTypography;
  labelWeight?: "400" | "500" | "600" | "700";
  labelColor?: string;
  numberOfLines?: number;
  accessibilityRole?: AccessibilityRole;
  accessibilityLabel?: string;
  style?: StyleProp<ViewStyle>;
}

function resolveChipColors(
  tone: AppChipTone,
  selected: boolean,
  theme: AppTheme,
): { bg: string; fg: string; border: string } {
  if (selected) {
    return {
      bg: theme.colors.primaryContainer,
      fg: theme.colors.onPrimaryContainer,
      border: theme.colors.primary,
    };
  }
  switch (tone) {
    case "primary":
      return {
        bg: theme.colors.primaryContainer,
        fg: theme.colors.onPrimaryContainer,
        border: theme.colors.primary,
      };
    case "verified":
      return {
        bg: theme.colors.verifiedBg,
        fg: theme.colors.verifiedFg,
        border: theme.colors.verifiedDot,
      };
    case "pending":
      return {
        bg: theme.colors.pendingBg,
        fg: theme.colors.pendingFg,
        border: theme.colors.pendingDot,
      };
    case "stale":
      return {
        bg: theme.colors.staleBg,
        fg: theme.colors.staleFg,
        border: theme.colors.staleFg,
      };
    case "danger":
      return {
        bg: theme.colors.dangerBg,
        fg: theme.colors.dangerFg,
        border: theme.colors.dangerBorder,
      };
    case "surface":
      return {
        bg: theme.colors.surfaceHigh,
        fg: theme.colors.textPrimary,
        border: theme.colors.borderSubtle,
      };
    case "neutral":
    default:
      return {
        bg: theme.colors.surfaceLow,
        fg: theme.colors.textPrimary,
        border: theme.colors.borderSubtle,
      };
  }
}

export function AppChip({
  label,
  onPress,
  tone = "neutral",
  size = "standard",
  selected = false,
  bordered = false,
  leadingDotColor,
  labelVariant,
  labelWeight,
  labelColor,
  numberOfLines = 2,
  accessibilityRole = "button",
  accessibilityLabel,
  style,
}: AppChipProps): React.JSX.Element {
  const theme = useAppTheme();
  const colors = resolveChipColors(tone, selected, theme);
  const resolvedVariant =
    labelVariant ?? (size === "compact" ? "labelSmall" : "labelMedium");

  const containerStyle: StyleProp<ViewStyle> = [
    styles.chipBase,
    size === "compact" ? styles.chipCompact : styles.chipStandard,
    {
      backgroundColor: colors.bg,
      borderRadius: theme.radii.pill,
      borderWidth: bordered || selected ? 1 : 0,
      borderColor: bordered || selected ? colors.border : "transparent",
    },
    style,
  ];

  const content = (
    <>
      {leadingDotColor && (
        <View style={[styles.chipDot, { backgroundColor: leadingDotColor }]} />
      )}
      <Text
        numberOfLines={numberOfLines}
        style={[
          theme.typography[resolvedVariant],
          styles.chipText,
          { color: labelColor ?? colors.fg },
          labelWeight ? { fontWeight: labelWeight } : null,
        ]}
      >
        {label}
      </Text>
    </>
  );

  if (!onPress) {
    return <View style={containerStyle}>{content}</View>;
  }

  return (
    <Pressable
      onPress={onPress}
      hitSlop={size === "compact" ? TOUCH_TARGETS.compactHitSlop : undefined}
      accessibilityRole={accessibilityRole}
      accessibilityLabel={accessibilityLabel ?? label}
      accessibilityState={accessibilityRole === "radio" ? { selected } : undefined}
      style={({ pressed }) => [
        containerStyle,
        pressed ? styles.pressed : null,
      ]}
    >
      {content}
    </Pressable>
  );
}

// ---------------------------------------------------------------------------
// AppInput
// ---------------------------------------------------------------------------

export interface AppInputProps extends Omit<TextInputProps, "allowFontScaling"> {
  accessibilityLabel: string;
  variant?: "bodyLarge" | "bodyMedium" | "monoSmall";
  style?: StyleProp<TextStyle>;
}

export function AppInput({
  accessibilityLabel,
  variant = "bodyMedium",
  multiline = false,
  style,
  ...rest
}: AppInputProps): React.JSX.Element {
  const theme = useAppTheme();
  return (
    <TextInput
      {...rest}
      multiline={multiline}
      accessibilityLabel={accessibilityLabel}
      placeholderTextColor={theme.colors.textTertiary}
      style={[
        theme.typography[variant],
        styles.inputBase,
        multiline ? styles.inputMultiline : null,
        {
          color: theme.colors.textPrimary,
          backgroundColor: theme.colors.surfaceLowest,
          borderColor: theme.colors.border,
          borderRadius: theme.radii.sm,
        },
        style,
      ]}
    />
  );
}

// ---------------------------------------------------------------------------
// ModalBackdrop
// ---------------------------------------------------------------------------

export interface ModalBackdropProps {
  onPress: () => void;
  accessibilityLabel: string;
}

export function ModalBackdrop({
  onPress,
  accessibilityLabel,
}: ModalBackdropProps): React.JSX.Element {
  const theme = useAppTheme();
  return (
    <Pressable
      style={[styles.backdrop, { backgroundColor: theme.colors.scrim }]}
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel}
    />
  );
}

const styles = StyleSheet.create({
  backdrop: {
    ...StyleSheet.absoluteFillObject,
  },
  centeredRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
  },
  pressed: {
    opacity: 0.78,
  },
  chipBase: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    maxWidth: "100%",
    gap: 8,
  },
  chipStandard: {
    minHeight: TOUCH_TARGETS.minSize,
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  chipCompact: {
    minHeight: 36,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  chipDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
  },
  chipText: {
    flexShrink: 1,
  },
  inputBase: {
    borderWidth: 1,
    minHeight: TOUCH_TARGETS.comfortableSize,
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  inputMultiline: {
    minHeight: 104,
    paddingVertical: 12,
  },
});
