import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  DARK_COLORS,
  LIGHT_COLORS,
  TOUCH_TARGETS,
  TYPOGRAPHY_TOKENS,
  type AppColors,
} from "../src/ui/tokens.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(__dirname, "../src/ui");

function parseHexRgb(hex: string): [number, number, number] {
  const cleaned = hex.trim().replace(/^#/, "");
  assert.equal(cleaned.length, 6, `Expected 6-digit hex color, got "${hex}"`);
  return [
    parseInt(cleaned.slice(0, 2), 16),
    parseInt(cleaned.slice(2, 4), 16),
    parseInt(cleaned.slice(4, 6), 16),
  ];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHexRgb(hex).map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(fgHex: string, bgHex: string): number {
  const l1 = relativeLuminance(fgHex);
  const l2 = relativeLuminance(bgHex);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

test("typography scale satisfies Apple HIG and Material 3 minimum readable sizes", () => {
  assert.ok(
    TYPOGRAPHY_TOKENS.bodyLarge.fontSize >= 16,
    `bodyLarge must be >= 16, got ${TYPOGRAPHY_TOKENS.bodyLarge.fontSize}`,
  );
  assert.ok(
    TYPOGRAPHY_TOKENS.headlineSmall.fontSize >= 22,
    `headlineSmall must be >= 22, got ${TYPOGRAPHY_TOKENS.headlineSmall.fontSize}`,
  );

  for (const [name, token] of Object.entries(TYPOGRAPHY_TOKENS)) {
    assert.ok(
      token.fontSize >= 13,
      `Typography token "${name}" (${token.fontSize}) violates 13 pt HIG Footnote floor`,
    );
    assert.ok(
      token.lineHeight >= Math.round(token.fontSize * 1.25),
      `Typography token "${name}" lineHeight (${token.lineHeight}) is too tight for fontSize ${token.fontSize}`,
    );
  }
});

test("touch target constants meet Apple HIG (44 pt) and Material 3 (48 dp) baselines", () => {
  assert.ok(TOUCH_TARGETS.minSize >= 44);
  assert.ok(TOUCH_TARGETS.comfortableSize >= 48);
});

function assertThemeContrast(themeName: string, colors: AppColors): void {
  const textSurfaces: Array<[string, string]> = [
    ["background", colors.background],
    ["surfaceLowest", colors.surfaceLowest],
    ["surfaceLow", colors.surfaceLow],
    ["surface", colors.surface],
    ["surfaceHigh", colors.surfaceHigh],
    ["surfaceHighest", colors.surfaceHighest],
  ];

  const textTokens: Array<[string, string]> = [
    ["textPrimary", colors.textPrimary],
    ["textSecondary", colors.textSecondary],
    ["textTertiary", colors.textTertiary],
  ];

  for (const [fgName, fg] of textTokens) {
    for (const [bgName, bg] of textSurfaces) {
      const ratio = contrastRatio(fg, bg);
      assert.ok(
        ratio >= 4.5,
        `${themeName}: ${fgName} (${fg}) on ${bgName} (${bg}) contrast ${ratio.toFixed(2)} < 4.5 (WCAG AA)`,
      );
    }
  }

  const semanticPairs: Array<[string, string, string, number]> = [
    ["onPrimary on primary", colors.onPrimary, colors.primary, 4.5],
    ["onPrimaryContainer on primaryContainer", colors.onPrimaryContainer, colors.primaryContainer, 4.5],
    ["primary on background", colors.primary, colors.background, 4.5],
    ["primary on surfaceLow", colors.primary, colors.surfaceLow, 4.5],
    ["primary on surfaceHigh", colors.primary, colors.surfaceHigh, 4.5],
    ["verifiedFg on verifiedBg", colors.verifiedFg, colors.verifiedBg, 4.5],
    ["verifiedFg on background (editorial kicker)", colors.verifiedFg, colors.background, 4.5],
    ["pendingFg on pendingBg", colors.pendingFg, colors.pendingBg, 4.5],
    ["staleFg on staleBg", colors.staleFg, colors.staleBg, 4.5],
    ["dangerFg on dangerBg", colors.dangerFg, colors.dangerBg, 4.5],
    ["dangerDot on background (editorial correction)", colors.dangerDot, colors.background, 4.5],
    ["diffAddedFg on diffAddedBg", colors.diffAddedFg, colors.diffAddedBg, 4.5],
    ["diffRemovedFg on diffRemovedBg", colors.diffRemovedFg, colors.diffRemovedBg, 4.5],
    ["dangerDot on surfaceLowest", colors.dangerDot, colors.surfaceLowest, 4.5],
    ["dangerDot on surfaceLow", colors.dangerDot, colors.surfaceLow, 4.5],
    ["dangerDot on surface", colors.dangerDot, colors.surface, 4.5],
    ["surfaceLowest on dangerDot", colors.surfaceLowest, colors.dangerDot, 4.5],
    ["border on surfaceLowest (WCAG 1.4.11)", colors.border, colors.surfaceLowest, 3.0],
    ["border on surfaceLow (WCAG 1.4.11)", colors.border, colors.surfaceLow, 3.0],
  ];

  for (const [label, fg, bg, minRatio] of semanticPairs) {
    const ratio = contrastRatio(fg, bg);
    assert.ok(
      ratio >= minRatio,
      `${themeName}: ${label} (${fg} on ${bg}) contrast ${ratio.toFixed(2)} < ${minRatio}`,
    );
  }
}

test("light and dark palettes satisfy WCAG 2.2 AA text (4.5:1) and control border (3:1) contrast", () => {
  assertThemeContrast("LIGHT_COLORS", LIGHT_COLORS);
  assertThemeContrast("DARK_COLORS", DARK_COLORS);
});

test("UI screens compose shared primitives with no raw fontSize, Pressable, or disabled font scaling", () => {
  const tsxFiles = fs
    .readdirSync(UI_DIR)
    .filter((file) => file.endsWith(".tsx"))
    .sort();
  assert.ok(tsxFiles.length > 0, "Expected at least one .tsx file in src/ui");

  for (const file of tsxFiles) {
    const source = fs.readFileSync(path.join(UI_DIR, file), "utf8");
    assert.equal(
      /\bfontSize\s*:/.test(source),
      false,
      `${file} contains a raw fontSize literal – use theme.typography.* or AppText instead`,
    );
    assert.equal(
      /["']#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})["']|rgba?\s*\(/.test(source),
      false,
      `${file} contains a raw color literal – use theme.colors.* from tokens.ts instead`,
    );
    assert.equal(
      /allowFontScaling\s*=\s*\{\s*false\s*\}/.test(source),
      false,
      `${file} disables Dynamic Type / system font scaling`,
    );
    if (file !== "primitives.tsx") {
      assert.equal(
        /<(?:Pressable|TouchableOpacity|TouchableHighlight|TouchableWithoutFeedback)\b/.test(
          source,
        ),
        false,
        `${file} uses a raw touchable directly – compose AppButton, AppIconButton, AppChip, or ModalBackdrop from primitives.tsx instead`,
      );
    }
  }
});
