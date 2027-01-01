package app.phonedive

import org.junit.Assert.assertEquals
import org.junit.Test

class CustomAgentTest {
    @Test fun normalizesCommonBaseUrls() {
        assertEquals(
            "https://api.groq.com/openai/v1/chat/completions",
            CustomAgentCatalog.normalizeEndpoint("https://api.groq.com/openai/v1"),
        )
        assertEquals(
            "https://api.mistral.ai/v1/chat/completions",
            CustomAgentCatalog.normalizeEndpoint("https://api.mistral.ai/v1/"),
        )
        assertEquals(
            "https://api.x.ai/v1/chat/completions",
            CustomAgentCatalog.normalizeEndpoint("https://api.x.ai"),
        )
        assertEquals(
            "http://192.168.1.100:11434/v1/chat/completions",
            CustomAgentCatalog.normalizeEndpoint("192.168.1.100:11434/v1"),
        )
        assertEquals(
            "https://my-agent.example.com/chat/completions",
            CustomAgentCatalog.normalizeEndpoint("https://my-agent.example.com/chat/completions"),
        )
        assertEquals("", CustomAgentCatalog.normalizeEndpoint("   "))
    }

    @Test fun buildsFriendlyChipLabels() {
        assertEquals("Groq", CustomAgentCatalog.chipLabel("", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"))
        assertEquals("My Bot", CustomAgentCatalog.chipLabel("My Bot", "https://example.com", "m1"))
        assertEquals("Ollama", CustomAgentCatalog.chipLabel("", "http://192.168.1.100:11434/v1", "llama3.2"))
        assertEquals("Any AI Agent", CustomAgentCatalog.chipLabel("", "", ""))
    }
}
