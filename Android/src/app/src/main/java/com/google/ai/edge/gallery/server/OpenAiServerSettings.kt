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

import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.ModelDownloadStatusType
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel

@Composable
internal fun OpenAiServerSettings(viewModel: ModelManagerViewModel) {
  val context = LocalContext.current
  val server by OpenAiServer.state.collectAsState()
  val gallery by viewModel.uiState.collectAsState()
  val models = gallery.tasks.firstOrNull { it.id == BuiltInTaskId.LLM_CHAT }?.models.orEmpty()
    .filter { it.isLiteRtLm && gallery.modelDownloadStatus[it.name]?.status == ModelDownloadStatusType.SUCCEEDED }
  var showModels by remember { mutableStateOf(false) }
  var selectedName by remember { mutableStateOf<String?>(null) }
  var lan by remember { mutableStateOf(false) }
  var apiKey by remember { mutableStateOf(OpenAiServer.initialApiKey(context)) }
  val validApiKey = OpenAiServer.isValidApiKey(apiKey)
  var permissionDenied by remember { mutableStateOf(false) }
  val selected = models.firstOrNull { it.name == selectedName } ?: models.firstOrNull()
  val permission = "android.permission.ACCESS_LOCAL_NETWORK"
  val requestPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
    permissionDenied = !it
  }

  Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
    Text("OpenAI API server")
    if (server.url != null) {
      SelectionContainer {
        Text("Base URL: ${server.url}\nAPI key: ${server.key}\nModel: ${server.model}")
      }
      Button(onClick = OpenAiServer::stop) { Text("Stop server") }
    } else if (server.busy) {
      Text("Updating server…")
    } else if (selected == null) {
      Text("Download a LiteRT-LM model in AI Chat to serve it.")
    } else {
      TextButton(onClick = { showModels = true }) { Text("Model: ${selected.name}") }
      Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(checked = lan, onCheckedChange = { lan = it })
        Text("Allow access from the local network")
      }
      if (lan) {
        Text("Use a trusted network. HTTP sends prompts and the API key without encryption.")
      }
      OutlinedTextField(
        value = apiKey,
        onValueChange = { apiKey = it },
        modifier = Modifier.fillMaxWidth(),
        label = { Text("API key") },
        supportingText = {
          Text(
            if (validApiKey) "Saved when the server starts."
            else "Enter an API key using letters, numbers, or symbols without spaces."
          )
        },
        isError = !validApiKey,
        singleLine = true,
        visualTransformation = PasswordVisualTransformation(),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
      )
      Button(enabled = validApiKey, onClick = {
        if (lan && Build.VERSION.SDK_INT >= 37 &&
          context.checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED
        ) {
          requestPermission.launch(permission)
        } else {
          permissionDenied = false
          OpenAiServer.start(context, selected, lan, apiKey)
        }
      }) { Text("Start server") }
      if (permissionDenied && lan) Text("Allow local network access in Android app settings.")
    }
    server.error?.let { Text(it) }
    Text("The server stops when you leave the app.")
  }

  if (showModels) {
    AlertDialog(
      onDismissRequest = { showModels = false },
      title = { Text("Choose a model to serve") },
      text = {
        Column(modifier = Modifier.verticalScroll(rememberScrollState())) {
          models.forEach { model ->
            Text(
              model.name,
              modifier = Modifier.fillMaxWidth().selectable(
                selected = model.name == selected?.name,
                role = Role.RadioButton,
                onClick = {
                  selectedName = model.name
                  showModels = false
                },
              ),
            )
          }
        }
      },
      confirmButton = { TextButton(onClick = { showModels = false }) { Text("Close") } },
    )
  }
}
