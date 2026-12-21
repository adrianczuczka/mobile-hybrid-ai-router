/**
 * Pluggable live public search seam used strictly AFTER `gatePendingChecks` approves a
 * blinded pending-check query. Never receives raw user prompts or PII.
 */

export interface PublicSearchSnippet {
  title: string;
  snippet: string;
  sourceUrl: string;
}

export interface OfflineCheckSearchClient {
  searchPublicFact(query: string, maxResults?: number): Promise<PublicSearchSnippet[]>;
}

export interface LiveSearchGatewayOptions {
  fetchFn?: typeof fetch;
  duckDuckGoBaseUrl?: string;
  duckDuckGoHtmlBaseUrl?: string;
  wikipediaApiBaseUrl?: string;
  /**
   * Optional backend clean-extraction search URL (for example
   * `https://your-host` or `https://your-host/v1/search/extract`). When configured,
   * queried first before falling back to keyless DuckDuckGo / Wikipedia search.
   */
  backendSearchUrl?: string | null;
  backendSearchUrlProvider?: () => string | null;
  backendApiKey?: string | null;
  timeoutMs?: number;
  userAgent?: string;
}

const DEFAULT_USER_AGENT = "HybridAiRouter-OfflineFirst/1.4 (ReactNative)";
const BROWSER_USER_AGENT =
  "Mozilla/5.0 (Linux; Android 15; Pixel 10 Pro XL) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36";
const HTML_TAG_RE = /<[^>]+>/g;
const DDG_TITLE_RE =
  /<a[^>]+class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi;
const DDG_SNIPPET_RE =
  /<(?:a|div)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/(?:a|div)>/gi;

function cleanHtmlSnippet(raw: string): string {
  return raw
    .replace(HTML_TAG_RE, "")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, "&")
    .replace(/&#039;|&#x27;|&apos;/gi, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&nbsp;/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function unwrapDuckDuckGoRedirectUrl(rawHref: string): string {
  const cleaned = cleanHtmlSnippet(rawHref);
  try {
    const normalized = cleaned.startsWith("//") ? `https:${cleaned}` : cleaned;
    const parsed = new URL(normalized, "https://duckduckgo.com");
    const uddg = parsed.searchParams.get("uddg");
    if (uddg && (uddg.startsWith("http://") || uddg.startsWith("https://"))) {
      return uddg;
    }
    if (normalized.startsWith("http://") || normalized.startsWith("https://")) {
      return normalized;
    }
  } catch {
    // Fall through cleanly.
  }
  return "";
}

/**
 * Extracts public search titles, URLs, and snippets from DuckDuckGo's keyless HTML
 * endpoint (`https://html.duckduckgo.com/html/`). Used strictly as a zero-backend
 * fallback when no `POST /v1/search/extract` server is configured.
 */
export function parseDuckDuckGoHtmlResults(
  html: string,
  maxResults: number,
): PublicSearchSnippet[] {
  if (!html || maxResults <= 0) return [];
  const titles: Array<{ url: string; title: string }> = [];
  DDG_TITLE_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = DDG_TITLE_RE.exec(html)) !== null) {
    const url = unwrapDuckDuckGoRedirectUrl(m[1] ?? "");
    const title = cleanHtmlSnippet(m[2] ?? "");
    if (title.length > 0) {
      titles.push({ url, title });
    }
  }

  const snippets: string[] = [];
  DDG_SNIPPET_RE.lastIndex = 0;
  while ((m = DDG_SNIPPET_RE.exec(html)) !== null) {
    const text = cleanHtmlSnippet(m[1] ?? "");
    if (text.length > 0) {
      snippets.push(text);
    }
  }

  const out: PublicSearchSnippet[] = [];
  const count = Math.min(maxResults, titles.length, snippets.length);
  for (let i = 0; i < count; i += 1) {
    out.push({
      title: titles[i].title.slice(0, 100),
      snippet: snippets[i].slice(0, 420),
      sourceUrl: titles[i].url,
    });
  }
  return out;
}

/**
 * Resolves the active `$0`-LLM `/v1/search/extract` backend URL.
 *
 * Priority: explicit user override in Settings -> baked-in app default (set via
 * `EXPO_PUBLIC_SEARCH_BACKEND_URL` or `app.json` `extra.defaultSearchBackendUrl`)
 * -> `null` (silent keyless DuckDuckGo HTML / Wikipedia fallback).
 */
export function resolveSearchBackendUrl(
  userOverride: string | null | undefined,
  defaultUrl: string | null | undefined = null,
): string | null {
  const candidates = [userOverride, defaultUrl];
  for (const raw of candidates) {
    const trimmed = (raw ?? "").trim();
    if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
      return trimmed.replace(/\/+$/, "");
    }
  }
  return null;
}

/**
 * Hybrid search gateway for Offline-First reconciliation.
 *
 * Primary path: stateless `$0`-LLM `POST /v1/search/extract` backend when configured.
 * Zero-backend fallback: DuckDuckGo HTML web search -> DuckDuckGo Instant Answer ->
 * Wikipedia Search API.
 */
export class LiveOfflineCheckSearchGateway implements OfflineCheckSearchClient {
  private readonly fetchFn: typeof fetch;
  private readonly duckDuckGoBaseUrl: string;
  private readonly duckDuckGoHtmlBaseUrl: string;
  private readonly wikipediaApiBaseUrl: string;
  private readonly backendSearchUrlProvider: () => string | null;
  private readonly backendApiKey: string | null;
  private readonly timeoutMs: number;
  private readonly userAgent: string;

  constructor(options: LiveSearchGatewayOptions = {}) {
    this.fetchFn = options.fetchFn ?? globalThis.fetch.bind(globalThis);
    this.duckDuckGoBaseUrl = options.duckDuckGoBaseUrl ?? "https://api.duckduckgo.com/";
    this.duckDuckGoHtmlBaseUrl =
      options.duckDuckGoHtmlBaseUrl ?? "https://html.duckduckgo.com/html/";
    this.wikipediaApiBaseUrl =
      options.wikipediaApiBaseUrl ?? "https://en.wikipedia.org/w/api.php";
    const staticUrl = options.backendSearchUrl?.trim() || null;
    this.backendSearchUrlProvider =
      options.backendSearchUrlProvider ?? (() => staticUrl);
    this.backendApiKey = options.backendApiKey?.trim() || null;
    this.timeoutMs = options.timeoutMs ?? 10_000;
    this.userAgent = options.userAgent ?? DEFAULT_USER_AGENT;
  }

  async searchPublicFact(query: string, maxResults = 3): Promise<PublicSearchSnippet[]> {
    const cleanQuery = query.trim();
    if (cleanQuery.length === 0 || maxResults <= 0) {
      return [];
    }

    const collected: PublicSearchSnippet[] = [];

    const backendUrl = this.backendSearchUrlProvider()?.trim() || null;
    if (backendUrl) {
      try {
        const backendItems = await this.queryBackend(backendUrl, cleanQuery, maxResults);
        if (backendItems.length > 0) {
          return backendItems.slice(0, maxResults);
        }
      } catch {
        // Fall through to keyless public fallbacks.
      }
    }

    if (collected.length < maxResults) {
      try {
        const htmlItems = await this.queryDuckDuckGoHtml(
          cleanQuery,
          maxResults - collected.length,
        );
        collected.push(...htmlItems);
      } catch {
        // Fall through to Instant Answer API.
      }
    }

    if (collected.length < maxResults) {
      try {
        const ddgItems = await this.queryDuckDuckGo(
          cleanQuery,
          maxResults - collected.length,
        );
        collected.push(...ddgItems);
      } catch {
        // Fall through to Wikipedia fallback.
      }
    }

    if (collected.length < maxResults) {
      try {
        const wikiItems = await this.queryWikipedia(
          cleanQuery,
          maxResults - collected.length,
        );
        collected.push(...wikiItems);
      } catch {
        // Return whatever was collected so far.
      }
    }

    const deduped: PublicSearchSnippet[] = [];
    const seenKeys = new Set<string>();
    for (const item of collected) {
      const key = item.sourceUrl.trim() || item.title.trim();
      if (!key || seenKeys.has(key)) continue;
      seenKeys.add(key);
      deduped.push(item);
      if (deduped.length >= maxResults) break;
    }
    return deduped;
  }

  private async fetchJson(
    url: string,
    extraHeaders?: Record<string, string>,
  ): Promise<unknown | null> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await this.fetchFn(url, {
        method: "GET",
        headers: {
          "User-Agent": this.userAgent,
          Accept: "application/json",
          ...(extraHeaders ?? {}),
        },
        signal: controller.signal,
      });
      if (!resp.ok) return null;
      const text = await resp.text();
      if (!text.trim()) return null;
      return JSON.parse(text) as unknown;
    } finally {
      clearTimeout(timer);
    }
  }

  private async queryBackend(
    backendBaseUrl: string,
    query: string,
    maxResults: number,
  ): Promise<PublicSearchSnippet[]> {
    const trimmed = backendBaseUrl.replace(/\/+$/, "");
    const endpoint = trimmed.endsWith("/v1/search/extract")
      ? trimmed
      : `${trimmed}/v1/search/extract`;

    const headers: Record<string, string> = {
      "User-Agent": this.userAgent,
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    if (this.backendApiKey) {
      headers.Authorization = `Bearer ${this.backendApiKey}`;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    let data: unknown = null;
    try {
      const resp = await this.fetchFn(endpoint, {
        method: "POST",
        headers,
        body: JSON.stringify({
          query: query.slice(0, 240),
          max_results: Math.min(5, Math.max(1, maxResults)),
          max_excerpt_chars: 900,
          fetch_pages: true,
        }),
        signal: controller.signal,
      });
      if (!resp.ok) return [];
      const text = await resp.text();
      if (!text.trim()) return [];
      data = JSON.parse(text) as unknown;
    } finally {
      clearTimeout(timer);
    }

    const rawList = Array.isArray(data)
      ? data
      : data && typeof data === "object" && Array.isArray((data as Record<string, unknown>).results)
        ? ((data as Record<string, unknown>).results as unknown[])
        : [];
    const out: PublicSearchSnippet[] = [];
    for (const elem of rawList) {
      if (!elem || typeof elem !== "object") continue;
      const item = elem as Record<string, unknown>;
      const title = typeof item.title === "string" ? item.title.trim() : "";
      const snippet = typeof item.snippet === "string" ? item.snippet.trim() : "";
      const sourceUrl =
        typeof item.url === "string"
          ? item.url.trim()
          : typeof item.sourceUrl === "string"
            ? item.sourceUrl.trim()
            : typeof item.source_url === "string"
              ? item.source_url.trim()
              : "";
      if (snippet.length > 0) {
        out.push({
          title: title || query,
          snippet: snippet.slice(0, 900),
          sourceUrl,
        });
      }
      if (out.length >= maxResults) break;
    }
    return out;
  }

  private async queryDuckDuckGoHtml(
    query: string,
    maxResults: number,
  ): Promise<PublicSearchSnippet[]> {
    const url = new URL(this.duckDuckGoHtmlBaseUrl);
    url.searchParams.set("q", query);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await this.fetchFn(url.toString(), {
        method: "GET",
        headers: {
          "User-Agent": BROWSER_USER_AGENT,
          Accept: "text/html,application/xhtml+xml",
        },
        signal: controller.signal,
      });
      if (!resp.ok) return [];
      const html = await resp.text();
      return parseDuckDuckGoHtmlResults(html, maxResults);
    } finally {
      clearTimeout(timer);
    }
  }

  private async queryDuckDuckGo(
    query: string,
    maxResults: number,
  ): Promise<PublicSearchSnippet[]> {
    const url = new URL(this.duckDuckGoBaseUrl);
    url.searchParams.set("q", query);
    url.searchParams.set("format", "json");
    url.searchParams.set("no_html", "1");
    url.searchParams.set("skip_disambig", "1");

    const data = await this.fetchJson(url.toString());
    if (!data || typeof data !== "object") return [];
    const root = data as Record<string, unknown>;

    const out: PublicSearchSnippet[] = [];
    const answer = typeof root.Answer === "string" ? root.Answer.trim() : "";
    const heading = typeof root.Heading === "string" ? root.Heading.trim() : "";
    const abstractText =
      typeof root.AbstractText === "string" ? root.AbstractText.trim() : "";
    const abstractUrl =
      typeof root.AbstractURL === "string" ? root.AbstractURL.trim() : "";
    const fallbackUrl = `https://duckduckgo.com/?q=${encodeURIComponent(query)}`;

    if (answer.length > 0) {
      out.push({
        title: heading || query,
        snippet: answer,
        sourceUrl: abstractUrl || fallbackUrl,
      });
    }
    if (abstractText.length > 0 && out.length < maxResults) {
      out.push({
        title: heading || query,
        snippet: abstractText.slice(0, 400),
        sourceUrl: abstractUrl || fallbackUrl,
      });
    }

    const related = root.RelatedTopics;
    if (Array.isArray(related) && out.length < maxResults) {
      for (const elem of related) {
        if (out.length >= maxResults) break;
        if (!elem || typeof elem !== "object") continue;
        const obj = elem as Record<string, unknown>;
        const text = typeof obj.Text === "string" ? obj.Text.trim() : "";
        const firstUrl = typeof obj.FirstURL === "string" ? obj.FirstURL.trim() : "";
        if (text.length > 0) {
          const titlePart = text.split(" - ")[0].slice(0, 80);
          out.push({
            title: titlePart || query,
            snippet: text.slice(0, 360),
            sourceUrl: firstUrl,
          });
        }
      }
    }

    return out;
  }

  private async queryWikipedia(
    query: string,
    maxResults: number,
  ): Promise<PublicSearchSnippet[]> {
    const url = new URL(this.wikipediaApiBaseUrl);
    url.searchParams.set("action", "query");
    url.searchParams.set("list", "search");
    url.searchParams.set("srsearch", query);
    url.searchParams.set("srlimit", String(Math.min(5, Math.max(1, maxResults))));
    url.searchParams.set("utf8", "1");
    url.searchParams.set("format", "json");

    const data = await this.fetchJson(url.toString());
    if (!data || typeof data !== "object") return [];
    const queryObj = (data as Record<string, unknown>).query as
      | Record<string, unknown>
      | undefined;
    const searchArr = queryObj?.search;
    if (!Array.isArray(searchArr)) return [];

    const out: PublicSearchSnippet[] = [];
    for (const elem of searchArr) {
      if (!elem || typeof elem !== "object") continue;
      const item = elem as Record<string, unknown>;
      const title = typeof item.title === "string" ? item.title.trim() : "";
      const rawSnippet = typeof item.snippet === "string" ? item.snippet.trim() : "";
      const cleanSnippet = cleanHtmlSnippet(rawSnippet);
      if (title.length === 0 || cleanSnippet.length === 0) continue;
      const slug = encodeURIComponent(title.replace(/ /g, "_"));
      out.push({
        title,
        snippet: cleanSnippet.slice(0, 400),
        sourceUrl: `https://en.wikipedia.org/wiki/${slug}`,
      });
    }
    return out;
  }
}
