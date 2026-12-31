package com.motarjama.app.core.network

import android.content.Context
import android.speech.tts.TextToSpeech
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class GroqTranslationManager(
    private val context: Context,
    private val client: OkHttpClient
) : TextToSpeech.OnInitListener {

    var onTextMessageReceived: ((String) -> Unit)? = null
    var onSourceTextReceived: ((String) -> Unit)? = null
    var onTurnComplete: (() -> Unit)? = null
    var onStatusChanged: ((String) -> Unit)? = null

    companion object {
        private const val TAG = "GroqTranslationManager"
        private const val GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
        private const val GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
        const val STT_MODEL = "whisper-large-v3-turbo"
        const val LLM_MODEL = "openai/gpt-oss-120b"

        // ~2.5 seconds of 16kHz, 16-bit mono PCM = 80,000 bytes
        private const val CHUNK_THRESHOLD_BYTES = 80_000
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val audioBuffer = ByteArrayOutputStream()
    private val isProcessing = AtomicBoolean(false)
    private var activeJob: Job? = null

    private var apiKey: String = ""
    private var targetLang: String = "ar"
    private var targetDialect: String = ""
    private var dubbingMode: String = "HYBRID"
    private var isConnected = false

    private var tts: TextToSpeech? = null
    private var isTtsReady = false

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            isTtsReady = true
            updateTtsLanguage(targetLang)
            Log.d(TAG, "Android TTS initialized for Groq mode")
        } else {
            Log.e(TAG, "Android TTS initialization failed: $status")
        }
    }

    private fun updateTtsLanguage(lang: String) {
        val code = lang.split("-")[0].lowercase(Locale.ROOT)
        val locale = Locale(code)
        tts?.language = locale
    }

    fun start(
        apiKey: String,
        targetLang: String,
        targetDialect: String = "",
        dubbingMode: String = "HYBRID"
    ) {
        this.apiKey = apiKey.trim()
        this.targetLang = targetLang
        this.targetDialect = targetDialect
        this.dubbingMode = dubbingMode

        if (this.apiKey.isEmpty()) {
            onStatusChanged?.invoke("Error: Missing Groq API Key")
            return
        }

        if (dubbingMode != "SUBTITLE_ONLY" && tts == null) {
            tts = TextToSpeech(context.applicationContext, this)
        }

        isConnected = true
        onStatusChanged?.invoke("Groq Ready ($LLM_MODEL)")
    }

    fun sendAudioChunk(pcmData: ByteArray) {
        if (!isConnected || pcmData.isEmpty()) return

        val readyChunk: ByteArray? = synchronized(audioBuffer) {
            audioBuffer.write(pcmData)
            if (audioBuffer.size() >= CHUNK_THRESHOLD_BYTES && !isProcessing.get()) {
                val bytes = audioBuffer.toByteArray()
                audioBuffer.reset()
                bytes
            } else {
                null
            }
        }

        if (readyChunk != null && isProcessing.compareAndSet(false, true)) {
            activeJob = scope.launch {
                try {
                    processAudioSegment(readyChunk)
                } catch (e: Exception) {
                    Log.e(TAG, "Groq processing error", e)
                    onStatusChanged?.invoke("Groq Error: ${e.message}")
                } finally {
                    isProcessing.set(false)
                }
            }
        }
    }

    private fun processAudioSegment(pcmBytes: ByteArray) {
        val wavBytes = pcm16ToWav(pcmBytes, sampleRate = 16000, channels = 1)
        val transcript = transcribeAudio(wavBytes).trim()
        if (transcript.isEmpty()) return

        val translated = translateText(transcript).trim()
        if (translated.isEmpty()) return

        onTextMessageReceived?.invoke("$translated ")
        onTurnComplete?.invoke()

        if (dubbingMode != "SUBTITLE_ONLY" && isTtsReady) {
            tts?.speak(translated, TextToSpeech.QUEUE_ADD, null, "groq_${System.currentTimeMillis()}")
        }
    }

    private fun transcribeAudio(wavBytes: ByteArray): String {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "file",
                "audio.wav",
                wavBytes.toRequestBody("audio/wav".toMediaType())
            )
            .addFormDataPart("model", STT_MODEL)
            .addFormDataPart("response_format", "json")
            .build()

        val request = Request.Builder()
            .url(GROQ_STT_URL)
            .addHeader("Authorization", "Bearer $apiKey")
            .post(requestBody)
            .build()

        client.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw RuntimeException("STT HTTP ${response.code}: $body")
            }
            return JSONObject(body).optString("text", "")
        }
    }

    private fun translateText(text: String): String {
        val targetLangCode = targetLang.split("-")[0]
        val dialectHint = com.motarjama.app.presentation.main.supportedDialects[targetLangCode]
            ?.find { it.code.equals(targetDialect, ignoreCase = true) }
            ?.promptInstruction ?: if (targetDialect.isNotEmpty()) "Use $targetDialect dialect." else ""

        val systemPrompt = "You are a real-time translator. Translate the user's spoken text naturally into language code '$targetLangCode'. $dialectHint Output ONLY the translated text without quotes, notes, or explanations."

        val payload = JSONObject().apply {
            put("model", LLM_MODEL)
            put("temperature", 0.2)
            put("messages", JSONArray().apply {
                put(JSONObject().put("role", "system").put("content", systemPrompt))
                put(JSONObject().put("role", "user").put("content", text))
            })
        }

        val request = Request.Builder()
            .url(GROQ_CHAT_URL)
            .addHeader("Authorization", "Bearer $apiKey")
            .addHeader("Content-Type", "application/json")
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()

        client.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw RuntimeException("Translate HTTP ${response.code}: $body")
            }
            val choices = JSONObject(body).optJSONArray("choices")
            if (choices != null && choices.length() > 0) {
                return choices.getJSONObject(0)
                    .optJSONObject("message")
                    ?.optString("content", "")
                    .orEmpty()
            }
            return ""
        }
    }

    private fun pcm16ToWav(pcmData: ByteArray, sampleRate: Int, channels: Int): ByteArray {
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val dataSize = pcmData.size
        val totalDataLen = dataSize + 36

        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(totalDataLen)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16) // PCM chunk size
            putShort(1) // AudioFormat = PCM
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(byteRate)
            putShort(blockAlign.toShort())
            putShort(bitsPerSample.toShort())
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
        }.array()

        return header + pcmData
    }

    fun disconnect() {
        isConnected = false
        activeJob?.cancel()
        synchronized(audioBuffer) { audioBuffer.reset() }
        tts?.stop()
        tts?.shutdown()
        tts = null
        isTtsReady = false
        scope.cancel()
        onStatusChanged?.invoke("Disconnected")
    }
}
