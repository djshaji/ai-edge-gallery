/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.server

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Log
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DEFAULT_MAX_TOKEN
import com.google.ai.edge.gallery.data.DEFAULT_TEMPERATURE
import com.google.ai.edge.gallery.data.DEFAULT_TOPK
import com.google.ai.edge.gallery.data.DEFAULT_TOPP
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.gson.GsonBuilder
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.engine.embeddedServer
import io.ktor.server.cio.CIO
import io.ktor.server.request.receiveChannel
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import io.ktor.utils.io.readRemaining
import java.net.Inet4Address
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.io.readByteArray

internal object OpenAiServer {
  private const val PORT = 8080
  private const val SETTINGS_NAME = "openai_server"
  private const val API_KEY_PREF = "api_key"
  private const val MAX_BODY_BYTES = 256 * 1024L
  private val gson = GsonBuilder().serializeNulls().create()
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
  private val lifecycle = Mutex()
  private val mutableState = MutableStateFlow(State())
  val state = mutableState.asStateFlow()
  private var session: Session? = null

  data class State(
    val url: String? = null,
    val key: String? = null,
    val model: String? = null,
    val busy: Boolean = false,
    val error: String? = null,
  )

  fun initialApiKey(context: Context): String =
    settings(context).getString(API_KEY_PREF, null) ?: "sk-gallery-${UUID.randomUUID()}"

  fun isValidApiKey(key: String): Boolean =
    key.isNotEmpty() && key.all { it in '!'..'~' }

  private fun settings(context: Context) =
    context.getSharedPreferences(SETTINGS_NAME, Context.MODE_PRIVATE)

  fun start(context: Context, model: Model, lan: Boolean, apiKey: String) {
    if (state.value.busy || session != null) return
    require(isValidApiKey(apiKey))
    val appContext = context.applicationContext
    mutableState.value = State(busy = true)
    scope.launch {
      lifecycle.withLock {
        try {
          val host = if (lan) lanAddress(appContext) else "127.0.0.1"
          val next = Session(appContext, model, host, apiKey)
          session = next
          next.server.startSuspend(wait = false)
          settings(appContext).edit().putString(API_KEY_PREF, apiKey).apply()
          mutableState.value = State(url = "http://$host:$PORT/v1", key = apiKey, model = model.name)
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          Log.w("GalleryOpenAiServer", "Unable to start the API server", e)
          closeSession()
          mutableState.value = State(error = e.message ?: "Unable to start the API server.")
        }
      }
    }
  }

  fun stop() {
    if (session == null && !state.value.busy) return
    scope.launch {
      lifecycle.withLock {
        mutableState.value = State(busy = true)
        try {
          closeSession()
        } finally {
          mutableState.value = State()
        }
      }
    }
  }

  private suspend fun closeSession() {
    val current = session ?: return
    session = null
    try {
      current.server.stopSuspend(gracePeriodMillis = 0, timeoutMillis = 1000)
    } catch (e: Exception) {
      Log.w("GalleryOpenAiServer", "Unable to stop the API listener", e)
    } finally {
      current.inference.withLock {
        withContext(Dispatchers.IO) { runCatching { current.engine?.close() } }
      }
    }
  }

  private fun lanAddress(context: Context): String {
    val manager = context.getSystemService(ConnectivityManager::class.java)
    val network = manager.activeNetwork
    val capabilities = manager.getNetworkCapabilities(network)
    require(
      capabilities?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true ||
        capabilities?.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) == true
    ) { "Connect to Wi-Fi or Ethernet to use LAN access." }
    return requireNotNull(
      manager.getLinkProperties(network)?.linkAddresses?.map { it.address }
        ?.filterIsInstance<Inet4Address>()?.firstOrNull()?.hostAddress
    ) { "The local network has no IPv4 address." }
  }

  private class Session(
    context: Context,
    private val model: Model,
    host: String,
    private val key: String,
  ) {
    val inference = Mutex()
    var engine: Engine? = null
    private val modelPath = model.getPath(context)
    private val contextTokens = model.getIntConfigValue(ConfigKeys.MAX_TOKENS, DEFAULT_MAX_TOKEN)
    private val accelerator = model.currentAccelerator ?: Accelerator.GPU
    private val backend =
      when (accelerator) {
        Accelerator.CPU -> Backend.CPU()
        Accelerator.GPU -> Backend.GPU()
        Accelerator.NPU, Accelerator.TPU ->
          Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
      }

    val server = embeddedServer(CIO, host = host, port = PORT) {
      routing {
        get("/v1/models") {
          if (authorized(call)) {
            call.json(mapOf("object" to "list", "data" to listOf(
              mapOf("id" to model.name, "object" to "model", "created" to 0, "owned_by" to "gallery")
            )))
          }
        }
        post("/v1/chat/completions") {
          if (authorized(call)) complete(call)
        }
      }
    }

    private suspend fun authorized(call: ApplicationCall): Boolean {
      val supplied = call.request.headers["Authorization"].orEmpty()
      if (MessageDigest.isEqual(supplied.toByteArray(), "Bearer $key".toByteArray())) return true
      call.error(HttpStatusCode.Unauthorized, "Invalid API key.", "invalid_api_key")
      return false
    }

    private suspend fun complete(call: ApplicationCall) {
      val request = try {
        val bytes = call.receiveChannel().readRemaining(MAX_BODY_BYTES + 1).readByteArray()
        if (bytes.size > MAX_BODY_BYTES) {
          call.error(HttpStatusCode.PayloadTooLarge, "Request exceeds 256 KiB.")
          return
        }
        parse(JsonParser.parseString(bytes.decodeToString()).asJsonObject)
      } catch (e: CancellationException) {
        throw e
      } catch (e: Exception) {
        call.error(HttpStatusCode.BadRequest, "Invalid chat request. Supply text messages ending with a user message, a model ID, and supported options.")
        return
      }
      if (request.model != model.name) {
        call.error(HttpStatusCode.NotFound, "The requested model is not being served.", "model_not_found")
        return
      }
      if ((accelerator == Accelerator.NPU || accelerator == Accelerator.TPU) &&
        (request.temperature != null || request.topP != null)
      ) {
        call.error(HttpStatusCode.BadRequest, "Sampling overrides are unavailable for this accelerator.")
        return
      }
      if (!inference.tryLock()) {
        call.error(HttpStatusCode.TooManyRequests, "The model is busy. Retry shortly.", "model_busy")
        return
      }
      try {
        val sampler =
          if (accelerator == Accelerator.NPU || accelerator == Accelerator.TPU) {
            null
          } else {
            SamplerConfig(
              topK = model.getIntConfigValue(ConfigKeys.TOPK, DEFAULT_TOPK),
              topP = request.topP ?: model.getFloatConfigValue(ConfigKeys.TOPP, DEFAULT_TOPP).toDouble(),
              temperature = request.temperature
                ?: model.getFloatConfigValue(ConfigKeys.TEMPERATURE, DEFAULT_TEMPERATURE).toDouble(),
            )
          }
        val loaded = engine ?: Engine(
          EngineConfig(modelPath = modelPath, backend = backend, maxNumTokens = contextTokens)
        ).also {
          try {
            it.initialize()
            engine = it
          } catch (e: Exception) {
            runCatching { it.close() }
            throw e
          }
        }
        val id = "chatcmpl-${UUID.randomUUID()}"
        val created = System.currentTimeMillis() / 1000
        fun event(message: Map<String, String>, finish: String? = null): String =
          gson.toJson(envelope(id, created, request.stream, message, finish))
        loaded.createConversation(
          ConversationConfig(
            systemInstruction = request.system?.let { Contents.of(it) },
            initialMessages = request.history,
            samplerConfig = sampler,
          )
        ).use { conversation ->
          if (request.stream) {
            call.respondTextWriter(ContentType.Text.EventStream) {
              suspend fun send(data: String) {
                write("data: $data\n\n")
                flush()
              }
              send(event(mapOf("role" to "assistant")))
              try {
                conversation.generate(request).collect { delta ->
                  if (delta.isNotEmpty()) send(event(mapOf("content" to delta)))
                }
              } catch (e: CancellationException) {
                throw e
              } catch (e: Exception) {
                Log.w("GalleryOpenAiServer", "Streaming inference failed", e)
                send(gson.toJson(errorBody("Model inference failed.", "server_error")))
                send("[DONE]")
                return@respondTextWriter
              }
              send(event(emptyMap(), "stop"))
              send("[DONE]")
            }
          } else {
            val reply = StringBuilder()
            conversation.generate(request).collect { reply.append(it) }
            call.json(envelope(id, created, false, mapOf("role" to "assistant", "content" to reply.toString()), "stop"))
          }
        }
      } catch (e: CancellationException) {
        throw e
      } catch (e: Exception) {
        Log.w("GalleryOpenAiServer", "Chat completion failed", e)
        if (!call.response.isCommitted) {
          call.error(HttpStatusCode.InternalServerError, "Model inference failed.", "server_error")
        }
      } finally {
        inference.unlock()
      }
    }

    private fun envelope(
      id: String, created: Long, stream: Boolean, message: Map<String, String>, finish: String?
    ): Map<String, Any> = mapOf(
      "id" to id,
      "created" to created,
      "model" to model.name,
      "object" to if (stream) "chat.completion.chunk" else "chat.completion",
      "choices" to listOf(mapOf(
        "index" to 0, (if (stream) "delta" else "message") to message, "finish_reason" to finish
      )),
    )
  }

  private fun Conversation.generate(request: ChatRequest) = callbackFlow {
    val finished = AtomicBoolean()
    sendMessageAsync(
      Contents.of(request.prompt),
      object : MessageCallback {
        override fun onMessage(message: Message) {
          if (trySend(message.toString()).isFailure) {
            channel.close(IllegalStateException("The response consumer fell behind."))
          }
        }

        override fun onDone() {
          finished.set(true)
          channel.close()
        }

        override fun onError(throwable: Throwable) {
          finished.set(true)
          channel.close(throwable)
        }
      },
      maxOutputToken = request.maxTokens,
    )
    awaitClose {
      if (!finished.get()) runCatching { cancelProcess() }
    }
  }

  private data class ChatRequest(
    val model: String,
    val system: String?,
    val history: List<Message>,
    val prompt: String,
    val stream: Boolean,
    val maxTokens: Int?,
    val temperature: Double?,
    val topP: Double?,
  )

  private fun parse(json: JsonObject): ChatRequest {
    require(json.keySet().all {
      it in setOf("model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature", "top_p")
    })
    fun JsonObject.text(name: String): String =
      getAsJsonPrimitive(name).also { require(it.isString) }.asString

    val messages = json.getAsJsonArray("messages").map {
      it.asJsonObject.text("role") to it.asJsonObject.text("content")
    }
    val instructions = messages.takeWhile { it.first == "system" || it.first == "developer" }
    val turns = messages.drop(instructions.size)
    require(turns.lastOrNull()?.first == "user")
    val history = turns.dropLast(1).map { (role, content) ->
      when (role) {
        "user" -> Message.user(content)
        "assistant" -> Message.model(content)
        else -> error("Unsupported message role")
      }
    }
    require(!(json.has("max_completion_tokens") && json.has("max_tokens")))
    val maxTokens = (json.getAsJsonPrimitive("max_completion_tokens") ?: json.getAsJsonPrimitive("max_tokens"))
      ?.let { require(it.isNumber); it.asString.toInt().also { count -> require(count > 0) } }
    fun samplingOption(name: String, range: ClosedFloatingPointRange<Double>): Double? =
      json.getAsJsonPrimitive(name)?.let {
        require(it.isNumber)
        it.asDouble.also { value -> require(value in range) }
      }
    return ChatRequest(
      model = json.text("model"),
      system = instructions.takeIf { it.isNotEmpty() }?.joinToString("\n\n") { it.second },
      history = history,
      prompt = turns.last().second,
      stream = json.getAsJsonPrimitive("stream")?.let { require(it.isBoolean); it.asBoolean } ?: false,
      maxTokens = maxTokens,
      temperature = samplingOption("temperature", 0.0..2.0),
      topP = samplingOption("top_p", 0.0..1.0),
    )
  }

  private fun errorBody(message: String, code: String) = mapOf(
    "error" to mapOf("message" to message, "type" to
      if (code == "server_error") "server_error" else "invalid_request_error", "code" to code)
  )

  private suspend fun ApplicationCall.error(
    status: HttpStatusCode, message: String, code: String = "invalid_request"
  ) {
    json(errorBody(message, code), status)
  }

  private suspend fun ApplicationCall.json(value: Any, status: HttpStatusCode = HttpStatusCode.OK) {
    respondText(gson.toJson(value), ContentType.Application.Json, status)
  }
}
