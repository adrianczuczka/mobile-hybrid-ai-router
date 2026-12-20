/**
 * Pure TypeScript LCS line diff builder mirroring Kotlin `OfflineDiffBuilder.kt`.
 */

export type DiffLineKind = "unchanged" | "removed" | "added";

export interface DiffLine {
  kind: DiffLineKind;
  text: string;
}

/**
 * Computes a deterministic line-by-line Longest Common Subsequence (LCS) diff
 * between `before` and `after` strings, matching Kotlin `OfflineDiffBuilder.buildLineDiff`.
 */
export function buildLineDiff(before: string, after: string): DiffLine[] {
  const a = before.split(/\r\n|\n|\r/);
  const b = after.split(/\r\n|\n|\r/);
  const n = a.length;
  const m = b.length;

  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(0),
  );

  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out.push({ kind: "unchanged", text: a[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      out.push({ kind: "removed", text: a[i] });
      i += 1;
    } else {
      out.push({ kind: "added", text: b[j] });
      j += 1;
    }
  }

  while (i < n) {
    out.push({ kind: "removed", text: a[i] });
    i += 1;
  }
  while (j < m) {
    out.push({ kind: "added", text: b[j] });
    j += 1;
  }

  return out;
}
