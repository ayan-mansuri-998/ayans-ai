package app.phonedive

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import kotlin.coroutines.coroutineContext

/** One-tap preset for popular OpenAI-compatible AI agents & local servers. */
data class CustomAgentPreset(
    val id: String,
    val label: String,
    val baseUrl: String,
    val model: String,
    val note: String,
    val needsKey: Boolean = true,
)

object CustomAgentCatalog {
    const val DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    const val DEFAULT_MODEL = "llama-3.3-70b-versatile"

    val presets = listOf(
        CustomAgentPreset("groq", "Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "Ultra-fast cloud AI"),
        CustomAgentPreset("mistral", "Mistral", "https://api.mistral.ai/v1", "mistral-large-latest", "Mistral API"),
        CustomAgentPreset("grok", "xAI Grok", "https://api.x.ai/v1", "grok-2-vision-1212", "Vision + reasoning"),
        CustomAgentPreset("together", "Together", "https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "Open-source models"),
        CustomAgentPreset("ollama", "Ollama", "http://192.168.1.100:11434/v1", "llama3.2", "Local Wi-Fi · No key", needsKey = false),
        CustomAgentPreset("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1", "local-model", "Local · No key", needsKey = false),
    )

    /** Normalizes any base URL into a valid OpenAI-compatible `/chat/completions` endpoint. */
    fun normalizeEndpoint(rawBaseUrl: String): String {
        val trimmed = rawBaseUrl.trim().trimEnd('/')
        if (trimmed.isEmpty()) return ""
        val withScheme = if (trimmed.startsWith("http://", ignoreCase = true) || trimmed.startsWith("https://", ignoreCase = true)) {
            trimmed
        } else {
            if (isLocalHost(trimmed)) "http://$trimmed" else "https://$trimmed"
        }
        return when {
            withScheme.endsWith("/chat/completions", ignoreCase = true) -> withScheme
            withScheme.endsWith("/v1", ignoreCase = true) ||
                withScheme.endsWith("/openai/v1", ignoreCase = true) ||
                withScheme.endsWith("/api/v1", ignoreCase = true) -> "$withScheme/chat/completions"
            else -> "$withScheme/v1/chat/completions"
        }
    }

    private fun isLocalHost(s: String): Boolean {
        val lower = s.lowercase(Locale.US)
        return lower.startsWith("localhost") ||
            lower.startsWith("127.") ||
            lower.startsWith("10.") ||
            lower.startsWith("192.168.") ||
            lower.startsWith("172.")
    }

    /** Short friendly label shown on the home chip (e.g. "Groq · llama-3.3"). */
    fun chipLabel(customName: String, baseUrl: String, model: String): String {
        if (customName.isNotBlank()) return customName.trim()
        val match = presets.firstOrNull { baseUrl.trim().startsWith(it.baseUrl.removeSuffix("/v1"), ignoreCase = true) }
        if (match != null) return match.label
        val host = runCatching {
            val clean = baseUrl.trim().substringAfter("://").substringBefore('/')
            clean.substringBefore(':').removePrefix("api.").substringBefore('.')
        }.getOrNull()?.takeIf { it.isNotBlank() }?.replaceFirstChar { it.uppercase(Locale.US) }
        return when {
            host != null -> "$host AI"
            model.isNotBlank() -> model.substringAfterLast('/')
            else -> "Any AI Agent"
        }
    }
}

/**
 * Universal OpenAI-compatible planner for Ayan's AI.
 * Works with Groq, Mistral, xAI Grok, Together, Ollama, LM Studio, vLLM, or any custom URL.
 * Supports SSE streaming, non-streaming JSON fallback, optional API key, and vision fallback.
 */
class CustomOpenAiPlanner(
    private val baseUrl: String,
    private val apiKey: String,
    private val model: String,
) : Planner {
    override val name = "custom:$model"

    private val jsonMedia = "application/json; charset=utf-8".toMediaType()
    private val endpoint get() = CustomAgentCatalog.normalizeEndpoint(baseUrl)

    override suspend fun stream(turn: Turn, onText: (String) -> Unit) {
        val target = endpoint
        if (target.isBlank()) throw PlannerError("Set your AI Base URL first")
        val wantImage = turn.image != null && "$target|$model" !in textOnlyEndpoints
        var emitted = false
        val tracking: (String) -> Unit = { chunk ->
            if (chunk.isNotEmpty()) emitted = true
            onText(chunk)
        }
        var lastError: Exception? = null
        for (attempt in 1..2) {
            try {
                streamOnce(target, turn, includeImage = wantImage && "$target|$model" !in textOnlyEndpoints, onText = tracking)
                return
            } catch (e: CancellationException) {
                throw e
            } catch (e: PlannerError) {
                val msg = e.message.orEmpty().lowercase(Locale.US)
                if (!emitted && wantImage && "$target|$model" !in textOnlyEndpoints && (
                        msg.contains("image_url") || msg.contains("vision") ||
                            msg.contains("multimodal") || msg.contains("does not support image") ||
                            msg.contains("unknown variant") || msg.contains("http 400")
                    )
                ) {
                    textOnlyEndpoints.add("$target|$model")
                    streamOnce(target, turn, includeImage = false, onText = tracking)
                    return
                }
                val retryable = !emitted && (
                    msg.contains("http 429") || msg.contains("http 502") ||
                        msg.contains("http 503") || msg.contains("http 504")
                )
                lastError = e
                if (!retryable || attempt == 2) throw e
                delay(350L * attempt)
            }
        }
        throw lastError ?: PlannerError("Custom AI failed")
    }

    private suspend fun streamOnce(target: String, turn: Turn, includeImage: Boolean, onText: (String) -> Unit) {
        val userContent: Any = if (includeImage && turn.image != null) {
            JSONArray()
                .put(JSONObject().put("type", "text").put("text", turn.text))
                .put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,${turn.image}")))
        } else {
            turn.text
        }
        val body = JSONObject()
            .put("model", model.trim())
            .put("stream", true)
            .put("temperature", 0.2)
            .put("max_tokens", if (turn.thinking) 1800 else 800)
            .put(
                "messages",
                JSONArray()
                    .put(JSONObject().put("role", "system").put("content", turn.system))
                    .put(JSONObject().put("role", "user").put("content", userContent))
            )
            .toString()

        val reqBuilder = Request.Builder()
            .url(target)
            .header("Accept", "text/event-stream, application/json")
            .post(body.toRequestBody(jsonMedia))
        val trimmedKey = apiKey.trim()
        if (trimmedKey.isNotEmpty()) {
            reqBuilder.header("Authorization", "Bearer $trimmedKey")
        }

        withContext(Dispatchers.IO) {
            val call = Http.cloud.newCall(reqBuilder.build())
            val reg = coroutineContext.job.invokeOnCompletion { runCatching { call.cancel() } }
            try {
                call.execute().use { res ->
                    if (!res.isSuccessful) {
                        val err = res.body?.string()?.take(300).orEmpty()
                        throw PlannerError("Custom AI HTTP ${res.code} $err".trim())
                    }
                    val contentType = res.header("Content-Type").orEmpty().lowercase(Locale.US)
                    // Handle servers that return plain JSON instead of SSE streaming.
                    if (!contentType.contains("event-stream")) {
                        val raw = res.body?.string().orEmpty()
                        if (raw.trimStart().startsWith("{")) {
                            val txt = runCatching {
                                JSONObject(raw).optJSONArray("choices")?.optJSONObject(0)
                                    ?.optJSONObject("message")?.optStringOrNull("content")
                            }.getOrNull()
                            if (!txt.isNullOrEmpty()) {
                                onText(txt)
                                return@use
                            }
                        }
                        // Fallback: parse lines if SSE arrived with wrong Content-Type.
                        raw.lineSequence().forEach { line ->
                            if (!line.startsWith("data:")) return@forEach
                            val data = line.substring(5).trim()
                            if (data == "[DONE]") return@use
                            extractChatDeltaContent(data)?.takeIf { it.isNotEmpty() }?.let(onText)
                        }
                        return@use
                    }
                    val reader = res.body?.charStream()?.buffered() ?: return@use
                    while (true) {
                        coroutineContext.ensureActive()
                        val line = reader.readLine() ?: break
                        if (!line.startsWith("data:")) continue
                        val data = line.substring(5).trim()
                        if (data == "[DONE]") break
                        val obj = runCatching { JSONObject(data) }.getOrNull() ?: continue
                        val errObj = obj.optJSONObject("error")
                        if (errObj != null) {
                            throw PlannerError(errObj.optStringOrNull("message") ?: "Custom AI error")
                        }
                        extractChatDeltaContent(data)?.takeIf { it.isNotEmpty() }?.let(onText)
                    }
                }
            } finally {
                reg.dispose()
            }
        }
    }

    companion object {
        private val textOnlyEndpoints: MutableSet<String> = java.util.Collections.synchronizedSet(HashSet())

        /** Lightweight connectivity probe for the "Test & Save" button. Returns Result with latency ms. */
        suspend fun testConnection(baseUrl: String, apiKey: String, model: String): Result<Long> = withContext(Dispatchers.IO) {
            runCatching {
                val target = CustomAgentCatalog.normalizeEndpoint(baseUrl)
                require(target.isNotBlank()) { "Enter a Base URL first" }
                require(model.trim().isNotBlank()) { "Enter a Model ID first" }
                val payload = JSONObject()
                    .put("model", model.trim())
                    .put("stream", false)
                    .put("max_tokens", 12)
                    .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", "Reply OK")))
                    .toString()
                val reqBuilder = Request.Builder()
                    .url(target)
                    .header("Accept", "application/json")
                    .post(payload.toRequestBody("application/json; charset=utf-8".toMediaType()))
                val trimmedKey = apiKey.trim()
                if (trimmedKey.isNotEmpty()) reqBuilder.header("Authorization", "Bearer $trimmedKey")

                val started = System.nanoTime()
                Http.cloud.newCall(reqBuilder.build()).execute().use { res ->
                    if (!res.isSuccessful) {
                        val err = res.body?.string()?.take(200).orEmpty()
                        error("HTTP ${res.code} ${err}".trim())
                    }
                    (System.nanoTime() - started) / 1_000_000L
                }
            }
        }
    }
}
