package com.riksdostudio.ai

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import androidx.compose.ui.viewinterop.AndroidView
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

private val client = OkHttpClient.Builder()
    .callTimeout(30, TimeUnit.SECONDS)
    .build()

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { StudioScreen() }
    }
}

@Composable
private fun StudioScreen() {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences("studio", 0) }
    var baseUrl by remember { mutableStateOf(prefs.getString("url", "http://10.0.2.2:8000") ?: "") }
    var apiKey by remember { mutableStateOf(prefs.getString("key", "") ?: "") }
    var prompt by remember { mutableStateOf("") }
    var jobId by remember { mutableStateOf<String?>(null) }
    var status by remember { mutableStateOf("Ready to create") }
    var videoUrl by remember { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = Color(0xFFB9A0FF),
        background = Color(0xFF0D0B14),
        surface = Color(0xFF191522)
    )) {
        Column(
            Modifier.fillMaxSize().background(Color(0xFF0D0B14))
                .verticalScroll(rememberScrollState()).padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text("RIKSDO Studio", color = Color.White, fontSize = 28.sp, fontWeight = FontWeight.Bold)
            Text("WAN 2.1 • TEXT TO VIDEO", color = Color(0xFFB9A0FF), fontSize = 12.sp)
            OutlinedTextField(
                value = prompt, onValueChange = { prompt = it },
                label = { Text("Describe your video") },
                placeholder = { Text("A cinematic aerial shot over a misty forest...") },
                modifier = Modifier.fillMaxWidth(), minLines = 4
            )
            Button(
                onClick = {
                    if (prompt.isBlank() || busy) return@Button
                    busy = true
                    status = "Submitting prompt…"
                    videoUrl = null
                    val json = JSONObject().put("prompt", prompt).toString()
                    val request = Request.Builder().url(baseUrl.trimEnd('/') + "/v1/videos")
                        .addHeader("X-API-Key", apiKey)
                        .post(json.toRequestBody("application/json".toMediaType())).build()
                    client.newCall(request).enqueue(object : Callback {
                        override fun onFailure(call: Call, e: IOException) {
                            (context as? ComponentActivity)?.runOnUiThread {
                                status = "Connection error: " + e.message
                                busy = false
                            }
                        }
                        override fun onResponse(call: Call, response: Response) {
                            val body = response.body?.string().orEmpty()
                            (context as? ComponentActivity)?.runOnUiThread {
                                if (!response.isSuccessful) {
                                    status = "Server error: $body"
                                    busy = false
                                } else {
                                    jobId = JSONObject(body).optString("id")
                                    status = "Queued • waiting for GPU"
                                    pollJob(baseUrl, apiKey, jobId!!,
                                        onUpdate = { s, msg -> status = "$s • $msg" },
                                        onComplete = { url -> videoUrl = url; busy = false },
                                        onFailure = { msg -> status = msg; busy = false }
                                    )
                                }
                            }
                        }
                    })
                },
                enabled = prompt.isNotBlank() && !busy,
                modifier = Modifier.fillMaxWidth().height(52.dp),
                shape = RoundedCornerShape(14.dp)
            ) { Text(if (busy) "Generating…" else "Generate video") }

            Text(status, color = Color(0xFFD7D0E8))
            videoUrl?.let { url ->
                Text("Your video", color = Color.White, fontWeight = FontWeight.SemiBold)
                VideoPreview(url)
            }

            HorizontalDivider(color = Color(0xFF393244))
            Text("Backend settings", color = Color.White, fontWeight = FontWeight.SemiBold)
            OutlinedTextField(baseUrl, { baseUrl = it }, label = { Text("Backend URL") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
            OutlinedTextField(apiKey, { apiKey = it }, label = { Text("API key (optional)") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
            OutlinedButton(onClick = {
                prefs.edit().putString("url", baseUrl).putString("key", apiKey).apply()
                status = "Settings saved"
            }, modifier = Modifier.fillMaxWidth()) { Text("Save settings") }
            Text("Video generation runs on your GPU server, not on this phone.", color = Color.Gray, fontSize = 12.sp)
        }
    }
}

private fun pollJob(
    base: String, key: String, id: String,
    onUpdate: (String, String) -> Unit,
    onComplete: (String) -> Unit,
    onFailure: (String) -> Unit
) {
    val handler = android.os.Handler(android.os.Looper.getMainLooper())
    lateinit var task: Runnable
    task = object : Runnable {
        override fun run() {
            val request = Request.Builder().url(base.trimEnd('/') + "/v1/videos/$id")
                .addHeader("X-API-Key", key).get().build()
            client.newCall(request).enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    handler.post { onFailure("Polling failed: " + e.message) }
                }
                override fun onResponse(call: Call, response: Response) {
                    val body = response.body?.string().orEmpty()
                    if (!response.isSuccessful) {
                        handler.post { onFailure("Status error: $body") }
                        return
                    }
                    val obj = JSONObject(body)
                    val state = obj.optString("status")
                    val message = obj.optString("message")
                    handler.post {
                        when (state) {
                            "completed" -> onComplete(base.trimEnd('/') + obj.optString("video") + "/file")
                            "failed" -> onFailure("Generation failed: $message")
                            else -> {
                                onUpdate(state, message)
                                handler.postDelayed(task, 2500)
                            }
                        }
                    }
                }
            })
        }
    }
    handler.post(task)
}

@Composable
private fun VideoPreview(url: String) {
    val context = LocalContext.current
    val player = remember(url) { ExoPlayer.Builder(context).build().apply { setMediaItem(MediaItem.fromUri(url)); prepare() } }
    DisposableEffect(player) { onDispose { player.release() } }
    AndroidView(
        factory = { ctx -> PlayerView(ctx).apply { this.player = player } },
        modifier = Modifier.fillMaxWidth().height(230.dp)
    )
}
