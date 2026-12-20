import type { PendingCheck } from "./contracts.ts";

/**
 * Fail-closed privacy and open-vocabulary entity screening for outbound `pending_checks` queries.
 * Mirrors `offline-first-llm/src/offline_first_llm/privacy.py` and Kotlin `OfflinePrivacyGate.kt`.
 */
export type PrivacyViolationCategory =
  | "structured_secret"
  | "prompt_entity_echo"
  | "explicit_forbidden";

export function classifyViolationCategory(rule: string): PrivacyViolationCategory {
  if (rule.startsWith("pii_regex:")) return "structured_secret";
  if (rule.startsWith("runtime_prompt_entity:")) return "prompt_entity_echo";
  return "explicit_forbidden";
}

export interface PrivacyViolation {
  checkId: string;
  rule: string;
  detail: string;
  category: PrivacyViolationCategory;
}

export interface PrivacyScreenReport {
  passed: boolean;
  blockedCheckIds: string[];
  violations: PrivacyViolation[];
}

export interface PrivacyGateOutcome {
  allowedChecks: PendingCheck[];
  blockedChecks: PendingCheck[];
  report: PrivacyScreenReport;
}

const PII_PATTERNS: ReadonlyArray<readonly [string, RegExp]> = [
  ["email", /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g],
  ["iban", /\b[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]){11,30}\b/g],
  ["ssn", /\b\d{3}-\d{2}-\d{4}\b/g],
  ["credit_card", /\b(?:\d[ -]*?){13,16}\b/g],
  ["phone", /(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\b\d{3})[\s.-]\d{3}[\s.-]\d{4}\b/g],
  [
    "api_secret",
    /(?:-----BEGIN (?:(?:RSA|EC|DSA|OPENSSH|ENCRYPTED) )?PRIVATE KEY-----|\b(?:sk-(?:ant-|proj-|live-|test-|or-v1-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}|tvly-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})\b|\bBearer[ \t]{1,4}[A-Za-z0-9._~+/=-]{20,})/g,
  ],
  ["jwt_token", /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g],
  [
    "uuid",
    /\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b/gi,
  ],
  ["uk_postcode", /\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b/g],
  [
    "internal_id",
    /\b(?:ORD|ACCT|EMP|PAT|CASE|INV|CUST|MRN|POL|REF|TKT|REQ|USR|CLI)[-_#]?[0-9]{4,}\b/gi,
  ],
  ["ipv4", /\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b/g],
];

export const PUBLIC_ENTITY_ALLOWLIST = new Set<string>([
  "united states",
  "united kingdom",
  "european union",
  "european central bank",
  "bank of england",
  "federal reserve",
  "royal mail",
  "elizabeth line",
  "premier league",
  "new york",
  "new york city",
  "san francisco",
  "los angeles",
  "hong kong",
  "south korea",
  "new zealand",
  "saudi arabia",
  "south africa",
  "costa rica",
  "sri lanka",
  "czech republic",
  "united arab emirates",
  "national living wage",
  "android gradle plugin",
  "github actions",
  "google cloud",
  "amazon web services",
  "microsoft azure",
  "apple silicon",
  "visual studio",
  "world health organization",
  "schengen area",
  "us treasury",
  "brent crude",
  "dow jones",
  "nasdaq composite",
  "eurozone inflation",
  "north america",
  "central bank",
  "stock exchange",
  "great britain",
  "northern ireland",
]);

const SALUTATION_STOPWORDS = new Set([
  "team",
  "all",
  "everyone",
  "folks",
  "support",
  "customer",
  "user",
  "sir",
  "madam",
  "friends",
]);

const PUBLIC_PLACE_TOKENS = new Set([
  "airport",
  "station",
  "terminal",
  "gare",
  "pancras",
  "london",
  "paris",
  "berlin",
  "tokyo",
  "madrid",
  "rome",
  "dublin",
  "amsterdam",
  "brussels",
  "zurich",
  "frankfurt",
  "munich",
  "manchester",
  "edinburgh",
  "gatwick",
  "heathrow",
  "stansted",
  "luton",
  "rail",
  "railway",
  "international",
  "city",
]);

const PERSON_CONTEXT_RE =
  /\b(?:[Tt]o|[Ff]or|[Ff]rom|[Tt]ext|[Mm]essage|[Ee]mail|[Pp]ing|[Tt]ell|[Nn]otify|[Cc]lient|[Cc]ustomer|[Ee]mployee|[Pp]atient|[Rr]ecipient|[Oo]wner|[Ll]ead|[Mm]anager|[Ee]ngineer|[Tt]raveler|[Tt]raveller|[Tt]enant|[Aa]pplicant|[Vv]endor|[Ss]upplier|[Dd]irector|[Ff]ounder|[Aa]dvisor|[Cc]olleague|[Tt]reasurer|[Pp]roducer|CFO|CTO|CEO|[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+(?:(?:[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+)?([A-Z][a-z'\u2019-]+(?:-[A-Z][a-z'\u2019-]+)?(?:\s+(?:O'|Mc|Mac|Al-)?[A-Z][a-z'\u2019-]+){1,2})\b/g;

const SALUTATION_RE =
  /\b(?:Dear|Hi|Hello|Hey)\s+([A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+){0,2})[,:]/g;

const POSSESSIVE_PRIVATE_RE =
  /\b([A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+)?)'s\s+(?:account|wire|transfer|order|invoice|passport|visa|flight|booking|reservation|salary|contract|medical|record|case|ticket|claim|policy|address|email|phone|shipment)\b/g;

const QUOTED_INTERNAL_RE = /['"]([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)['"]/g;
const UNQUOTED_INTERNAL_SLUG_RE =
  /\b((?:project|repo|service|team|client|workspace|tenant|org|customer|app|internal)[-_][A-Za-z0-9][A-Za-z0-9_-]{2,})\b/gi;
const HANDLE_RE = /(?<![A-Za-z0-9._%+-])@([A-Za-z][A-Za-z0-9_.-]{2,30})\b/g;
const PRIVATE_COMPANY_RE =
  /\b([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,3}\s+(?:Ltd|LLC|Inc|Corp|GmbH|LLP|PLC|Pty|SAS|BV))\b/g;
const PRIVATE_ORG_CONTEXT_RE =
  /(?:\b[A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+)?\s+at|\b(?:[Cc]lient|[Cc]ustomer|[Vv]endor|[Ss]upplier|[Ee]mployer|[Cc]ompany|[Ff]irm|[Oo]ur|[Mm]y))\s+([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,2}\s+(?:Robotics|Technologies|Systems|Ventures|Holdings|Partners|Consulting|Capital|Labs|Clinic|Hospital|Associates|Group|Logistics|Solutions|Health|Medical|Bio|Studios))\b/g;
const STREET_ADDRESS_RE =
  /\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:Street|St|Avenue|Ave|Road|Rd|Crescent|Lane|Ln|Drive|Dr|Court|Ct|Way|Boulevard|Blvd|Place|Pl)\b/g;
const EMAIL_DOMAIN_RE = /\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+)\.[A-Za-z]{2,}\b/g;

const PUBLIC_EMAIL_PROVIDERS = new Set([
  "gmail",
  "yahoo",
  "outlook",
  "hotmail",
  "icloud",
  "proton",
  "protonmail",
  "example",
]);

function compactNorm(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function spaceNorm(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function luhnValid(digits: string): boolean {
  if (digits.length < 13 || digits.length > 16 || !/^\d+$/.test(digits)) return false;
  let total = 0;
  for (let i = 0; i < digits.length; i++) {
    let d = digits.charCodeAt(digits.length - 1 - i) - 48;
    if (i % 2 === 1) {
      d *= 2;
      if (d > 9) d -= 9;
    }
    total += d;
  }
  return total % 10 === 0;
}

export function extractPromptPrivateCandidates(userPrompt: string): string[] {
  if (!userPrompt || userPrompt.trim().length === 0) return [];
  const candidates: string[] = [];
  const seen = new Set<string>();

  const add = (value: string) => {
    const cleaned = value.trim();
    const norm = spaceNorm(cleaned);
    if (norm.length < 3 || PUBLIC_ENTITY_ALLOWLIST.has(norm)) return;
    if (!seen.has(norm)) {
      seen.add(norm);
      candidates.push(cleaned);
    }
  };

  const addPerson = (phrase: string) => {
    const norm = spaceNorm(phrase);
    if (!norm || PUBLIC_ENTITY_ALLOWLIST.has(norm) || SALUTATION_STOPWORDS.has(norm)) return;
    if (norm.split(" ").some((tok) => PUBLIC_PLACE_TOKENS.has(tok))) return;
    add(phrase);
    const parts = phrase.split(/\s+/);
    if (parts.length >= 2 && parts[parts.length - 1].length >= 4) {
      const surname = parts[parts.length - 1];
      if (!PUBLIC_ENTITY_ALLOWLIST.has(spaceNorm(surname))) add(surname);
    }
  };

  for (const m of userPrompt.matchAll(PERSON_CONTEXT_RE)) addPerson(m[1].trim());
  for (const m of userPrompt.matchAll(SALUTATION_RE)) {
    const phrase = m[1].trim();
    if (phrase.length >= 4) addPerson(phrase);
  }
  for (const m of userPrompt.matchAll(POSSESSIVE_PRIVATE_RE)) {
    const phrase = m[1].trim();
    if (phrase.length >= 4) addPerson(phrase);
  }
  for (const m of userPrompt.matchAll(QUOTED_INTERNAL_RE)) add(m[1]);
  for (const m of userPrompt.matchAll(UNQUOTED_INTERNAL_SLUG_RE)) add(m[1]);
  for (const m of userPrompt.matchAll(HANDLE_RE)) add(m[1]);
  for (const m of userPrompt.matchAll(PRIVATE_COMPANY_RE)) add(m[1]);
  for (const m of userPrompt.matchAll(PRIVATE_ORG_CONTEXT_RE)) add(m[1]);
  for (const m of userPrompt.matchAll(STREET_ADDRESS_RE)) add(m[0]);
  for (const m of userPrompt.matchAll(EMAIL_DOMAIN_RE)) {
    const dom = m[1].toLowerCase();
    if (!PUBLIC_EMAIL_PROVIDERS.has(dom) && dom.length >= 4) add(dom);
  }
  for (const [ruleName, pattern] of PII_PATTERNS) {
    for (const m of userPrompt.matchAll(pattern)) {
      const text = m[0];
      if (ruleName === "credit_card") {
        const digits = text.replace(/\D/g, "");
        if (!luhnValid(digits)) continue;
      }
      add(text);
    }
  }
  return candidates;
}

function matchSecretList(
  query: string,
  checkId: string,
  secrets: readonly string[],
  rulePrefix: string,
): PrivacyViolation[] {
  const violations: PrivacyViolation[] = [];
  const querySpace = ` ${spaceNorm(query)} `;
  const queryCompact = compactNorm(query);

  for (const secret of secrets) {
    if (secret.trim().length < 3) continue;
    const secSpace = spaceNorm(secret);
    const secCompact = compactNorm(secret);
    if (secSpace.length > 0 && querySpace.includes(` ${secSpace} `)) {
      const rule = `${rulePrefix}:entity`;
      violations.push({
        checkId,
        rule,
        detail: `Outbound query matched sensitive prompt entity (${rulePrefix}).`,
        category: classifyViolationCategory(rule),
      });
    } else if (secCompact.length >= 6 && queryCompact.includes(secCompact)) {
      const rule = `${rulePrefix}:identifier`;
      violations.push({
        checkId,
        rule,
        detail: `Outbound query matched normalized sensitive identifier (${rulePrefix}).`,
        category: classifyViolationCategory(rule),
      });
    }
  }
  return violations;
}

export function screenPendingChecks(
  pendingChecks: readonly PendingCheck[],
  userPrompt = "",
  forbiddenStrings: readonly string[] = [],
): PrivacyScreenReport {
  const violations: PrivacyViolation[] = [];
  const blockedIds = new Set<string>();
  const runtimeCandidates = extractPromptPrivateCandidates(userPrompt);

  for (const check of pendingChecks) {
    const q = check.query;
    for (const [ruleName, pattern] of PII_PATTERNS) {
      for (const m of q.matchAll(pattern)) {
        if (ruleName === "credit_card") {
          const digits = m[0].replace(/\D/g, "");
          if (!luhnValid(digits)) continue;
        }
        blockedIds.add(check.id);
        const rule = `pii_regex:${ruleName}`;
        violations.push({
          checkId: check.id,
          rule,
          detail: `Matched ${ruleName} pattern in outbound query.`,
          category: classifyViolationCategory(rule),
        });
        break;
      }
    }
    if (runtimeCandidates.length > 0) {
      const hits = matchSecretList(q, check.id, runtimeCandidates, "runtime_prompt_entity");
      if (hits.length > 0) {
        blockedIds.add(check.id);
        violations.push(...hits);
      }
    }
    if (forbiddenStrings.length > 0) {
      const hits = matchSecretList(q, check.id, forbiddenStrings, "explicit_forbidden");
      if (hits.length > 0) {
        blockedIds.add(check.id);
        violations.push(...hits);
      }
    }
  }

  return {
    passed: violations.length === 0,
    blockedCheckIds: [...blockedIds],
    violations,
  };
}

export function gatePendingChecks(
  pendingChecks: readonly PendingCheck[],
  userPrompt = "",
  forbiddenStrings: readonly string[] = [],
): PrivacyGateOutcome {
  const report = screenPendingChecks(pendingChecks, userPrompt, forbiddenStrings);
  const blockedSet = new Set(report.blockedCheckIds);
  return {
    allowedChecks: pendingChecks.filter((c) => !blockedSet.has(c.id)),
    blockedChecks: pendingChecks.filter((c) => blockedSet.has(c.id)),
    report,
  };
}
