package com.hybridai.router.app.offlinefirst

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody

data class PublicSearchSnippet(
    val title: String,
    val snippet: String,
    val sourceUrl: String,
)

/**
 * Pluggable live public search seam used strictly AFTER [OfflinePrivacyGate] approves a blinded
 * pending-check query. Never receives raw user prompts or PII.
 */
interface OfflineCheckSearchClient {
    suspend fun searchPublicFact(query: String, maxResults: Int = 3): List<PublicSearchSnippet>
}

/**
 * Live search gateway for Offline-First reconciliation.
 *
 * When a valid backend base URL is configured, calls the `$0`-LLM clean-extraction endpoint
 * `POST /v1/search/extract` (reusing `CompositeSearchProvider` + SSRF-safe `SafePageFetcher`).
 * Falls back automatically to direct DuckDuckGo Instant Answer and Wikipedia Search APIs
 * whenever no backend is configured or the backend is unreachable.
 */
class LiveOfflineCheckSearchGateway(
    private val okHttpClient: OkHttpClient,
    private val duckDuckGoBaseUrl: String = "https://api.duckduckgo.com/",
    private val wikipediaApiBaseUrl: String = "https://en.wikipedia.org/w/api.php",
    private val backendBaseUrlProvider: () -> String? = { null },
    private val backendAuthTokenProvider: () -> String? = { null },
    private val duckDuckGoHtmlBaseUrl: String = "https://html.duckduckgo.com/html/",
) : OfflineCheckSearchClient {

    private val json = Json { ignoreUnknownKeys = true }

    override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> =
        withContext(Dispatchers.IO) {
            val cleanQuery = query.trim()
            if (cleanQuery.isEmpty() || maxResults <= 0) return@withContext emptyList()

            val collected = mutableListOf<PublicSearchSnippet>()

            val backendBaseUrl = backendBaseUrlProvider()?.trim().orEmpty()
            if (isUsableBackendBaseUrl(backendBaseUrl)) {
                val backendResults = runCatching {
                    queryBackendExtract(backendBaseUrl, cleanQuery, maxResults)
                }.getOrNull().orEmpty()
                if (backendResults.isNotEmpty()) {
                    return@withContext backendResults.take(maxResults)
                }
            }

            if (collected.size < maxResults) {
                val remaining = maxResults - collected.size
                runCatching { queryDuckDuckGoHtml(cleanQuery, remaining) }
                    .getOrNull()
                    ?.let { collected.addAll(it) }
            }

            if (collected.size < maxResults) {
                val remaining = maxResults - collected.size
                runCatching { queryDuckDuckGo(cleanQuery, remaining) }
                    .getOrNull()
                    ?.let { collected.addAll(it) }
            }

            if (collected.size < maxResults) {
                val remaining = maxResults - collected.size
                runCatching { queryWikipedia(cleanQuery, remaining) }
                    .getOrNull()
                    ?.let { collected.addAll(it) }
            }

            collected
                .distinctBy { it.sourceUrl.ifBlank { it.title } }
                .take(maxResults)
        }

    private fun isUsableBackendBaseUrl(rawUrl: String): Boolean {
        if (rawUrl.isBlank()) return false
        val parsed = rawUrl.toHttpUrlOrNull() ?: return false
        if (parsed.host.equals("api.example.invalid", ignoreCase = true)) return false
        return parsed.scheme == "http" || parsed.scheme == "https"
    }

    private fun queryBackendExtract(
        backendBaseUrl: String,
        query: String,
        maxResults: Int,
    ): List<PublicSearchSnippet> {
        val base = backendBaseUrl.trimEnd('/')
        val endpoint = if (base.endsWith("/v1/search/extract")) {
            base
        } else {
            "$base/v1/search/extract"
        }
        val payload = buildJsonObject {
            put("query", query.take(240))
            put("max_results", maxResults.coerceIn(1, 5))
            put("max_excerpt_chars", 900)
            put("fetch_pages", true)
        }.toString()

        val reqBuilder = Request.Builder()
            .url(endpoint)
            .header("User-Agent", USER_AGENT)
            .header("Accept", "application/json")
            .post(payload.toRequestBody(JSON_MEDIA_TYPE))

        val token = backendAuthTokenProvider()?.trim().orEmpty()
        if (token.isNotEmpty()) {
            reqBuilder.header("Authorization", "Bearer $token")
        }

        okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
            if (!resp.isSuccessful) return emptyList()
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) return emptyList()
            val root = json.parseToJsonElement(body).jsonObject
            val results = root["results"]?.jsonArray ?: return emptyList()
            return results.mapNotNull { elem ->
                val item = elem as? JsonObject ?: return@mapNotNull null
                val title = item["title"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                val snippet = item["snippet"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                val url = item["url"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                if (snippet.isEmpty()) return@mapNotNull null
                PublicSearchSnippet(
                    title = title.ifEmpty { query },
                    snippet = snippet.take(900),
                    sourceUrl = url,
                )
            }
        }
    }

    private fun queryDuckDuckGoHtml(query: String, maxResults: Int): List<PublicSearchSnippet> {
        val url = duckDuckGoHtmlBaseUrl.toHttpUrl().newBuilder()
            .addQueryParameter("q", query)
            .build()
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", BROWSER_USER_AGENT)
            .header("Accept", "text/html,application/xhtml+xml")
            .get()
            .build()

        okHttpClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) return emptyList()
            val html = resp.body?.string().orEmpty()
            if (html.isBlank()) return emptyList()

            val titles = DDG_HTML_TITLE_RE.findAll(html).mapNotNull { m ->
                val rawHref = cleanHtml(m.groupValues[1])
                val title = cleanHtml(m.groupValues[2])
                if (title.isEmpty()) null else Pair(unwrapDdgUrl(rawHref), title)
            }.toList()

            val snippets = DDG_HTML_SNIPPET_RE.findAll(html).mapNotNull { m ->
                val snippet = cleanHtml(m.groupValues[1])
                snippet.ifEmpty { null }
            }.toList()

            val count = minOf(maxResults, titles.size, snippets.size)
            val out = mutableListOf<PublicSearchSnippet>()
            for (i in 0 until count) {
                out.add(
                    PublicSearchSnippet(
                        title = titles[i].second.take(100),
                        snippet = snippets[i].take(420),
                        sourceUrl = titles[i].first,
                    ),
                )
            }
            return out
        }
    }

    private fun cleanHtml(raw: String): String =
        raw
            .replace(HTML_TAG_RE, "")
            .replace("&quot;", "\"")
            .replace("&amp;", "&")
            .replace("&#039;", "'")
            .replace("&#x27;", "'")
            .replace("&apos;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&nbsp;", " ")
            .replace(Regex("\\s+"), " ")
            .trim()

    private fun unwrapDdgUrl(rawHref: String): String {
        val normalized = if (rawHref.startsWith("//")) "https:$rawHref" else rawHref
        val parsed = normalized.toHttpUrlOrNull()
        val uddg = parsed?.queryParameter("uddg")
        if (!uddg.isNullOrBlank() && (uddg.startsWith("http://") || uddg.startsWith("https://"))) {
            return uddg
        }
        return if (normalized.startsWith("http://") || normalized.startsWith("https://")) {
            normalized
        } else {
            ""
        }
    }

    private fun queryDuckDuckGo(query: String, maxResults: Int): List<PublicSearchSnippet> {
        val url = duckDuckGoBaseUrl.toHttpUrl().newBuilder()
            .addQueryParameter("q", query)
            .addQueryParameter("format", "json")
            .addQueryParameter("no_html", "1")
            .addQueryParameter("skip_disambig", "1")
            .build()
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", USER_AGENT)
            .get()
            .build()

        okHttpClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) return emptyList()
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) return emptyList()
            val root = json.parseToJsonElement(body).jsonObject
            val out = mutableListOf<PublicSearchSnippet>()

            val answer = root["Answer"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
            val heading = root["Heading"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
            val abstractText = root["AbstractText"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
            val abstractUrl = root["AbstractURL"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()

            if (answer.isNotEmpty()) {
                out.add(
                    PublicSearchSnippet(
                        title = heading.ifEmpty { query },
                        snippet = answer,
                        sourceUrl = abstractUrl.ifEmpty { "https://duckduckgo.com/?q=${encodeSimple(query)}" },
                    ),
                )
            }
            if (abstractText.isNotEmpty() && out.size < maxResults) {
                out.add(
                    PublicSearchSnippet(
                        title = heading.ifEmpty { query },
                        snippet = abstractText.take(400),
                        sourceUrl = abstractUrl.ifEmpty { "https://duckduckgo.com/?q=${encodeSimple(query)}" },
                    ),
                )
            }

            val related = root["RelatedTopics"]?.jsonArray
            if (related != null && out.size < maxResults) {
                for (elem in related) {
                    if (out.size >= maxResults) break
                    val obj = elem as? JsonObject ?: continue
                    val text = obj["Text"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                    val firstUrl = obj["FirstURL"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                    if (text.isNotEmpty()) {
                        out.add(
                            PublicSearchSnippet(
                                title = text.substringBefore(" - ").take(80),
                                snippet = text.take(360),
                                sourceUrl = firstUrl,
                            ),
                        )
                    }
                }
            }
            return out
        }
    }

    private fun queryWikipedia(query: String, maxResults: Int): List<PublicSearchSnippet> {
        val url = wikipediaApiBaseUrl.toHttpUrl().newBuilder()
            .addQueryParameter("action", "query")
            .addQueryParameter("list", "search")
            .addQueryParameter("srsearch", query)
            .addQueryParameter("srlimit", maxResults.coerceIn(1, 5).toString())
            .addQueryParameter("utf8", "1")
            .addQueryParameter("format", "json")
            .build()
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", USER_AGENT)
            .get()
            .build()

        okHttpClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) return emptyList()
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) return emptyList()
            val root = json.parseToJsonElement(body).jsonObject
            val searchArr = root["query"]?.jsonObject?.get("search")?.jsonArray ?: return emptyList()
            return searchArr.mapNotNull { elem ->
                val item = elem as? JsonObject ?: return@mapNotNull null
                val title = item["title"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                val rawSnippet = item["snippet"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
                val cleanSnippet = rawSnippet
                    .replace(HTML_TAG_RE, "")
                    .replace("&quot;", "\"")
                    .replace("&amp;", "&")
                    .replace("&#039;", "'")
                    .trim()
                if (title.isEmpty() || cleanSnippet.isEmpty()) return@mapNotNull null
                val slug = title.replace(' ', '_')
                PublicSearchSnippet(
                    title = title,
                    snippet = cleanSnippet.take(400),
                    sourceUrl = "https://en.wikipedia.org/wiki/$slug",
                )
            }
        }
    }

    private fun encodeSimple(text: String): String =
        java.net.URLEncoder.encode(text, "UTF-8")

    companion object {
        private const val USER_AGENT = "HybridAiRouter-OfflineFirst/1.4 (Android)"
        private const val BROWSER_USER_AGENT =
            "Mozilla/5.0 (Linux; Android 15; Pixel 10 Pro XL) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        private val HTML_TAG_RE = Regex("<[^>]+>")
        private val DDG_HTML_TITLE_RE = Regex(
            """<a[^>]+class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>""",
            RegexOption.IGNORE_CASE,
        )
        private val DDG_HTML_SNIPPET_RE = Regex(
            """<(?:a|div)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</(?:a|div)>""",
            RegexOption.IGNORE_CASE,
        )
    }
}
