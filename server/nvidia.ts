import type { Content, FunctionCall } from "@google/genai";
import {
  JARVIS_TOOLS,
  NVIDIA_MODEL_OPTIONS,
  type ModelOption,
} from "./config.ts";
import type { ClassifiedError } from "./gemini.ts";

const DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1";
const MODEL_CACHE_TTL_MS = 10 * 60_000;
const NON_CHAT_MODEL_RE =
  /embed|rerank|guard|shield|reward|safety|parse|ocr|clip|whisper|parakeet|canary|riva|flux|stable-diffusion|sdxl|cosmos|video|audio|tts|asr|translate|bge-|nvclip|deplot|paligemma|grounding|yolox|streampetr/i;

let cachedNvidiaModels: { expiresAt: number; models: ModelOption[] } | null = null;

function scoreNvidiaModel(id: string): number {
  const lower = id.toLowerCase();
  if (lower.includes("nemotron") && lower.includes("lightning")) return 100;
  if (lower.includes("nemotron") && lower.includes("ultra")) return 98;
  if (lower.includes("nemotron") && lower.includes("bolt")) return 95;
  if (lower.includes("nemotron") && lower.includes("super")) return 92;
  if (lower.includes("nemotron") && lower.includes("nano")) return 90;
  if (lower.includes("nemotron")) return 85;
  if (lower.includes("flash") || lower.includes("fast") || lower.includes("mini")) return 72;
  if (lower.includes("llama-4") || lower.includes("llama-3.3")) return 70;
  if (lower.includes("qwen3") || lower.includes("qwen2.5")) return 68;
  if (lower.includes("deepseek")) return 65;
  if (lower.includes("mistral") || lower.includes("gemma")) return 60;
  return 20;
}

function formatNvidiaModelOption(id: string): ModelOption {
  const lower = id.toLowerCase();
  const shortName = id.split("/").pop() || id;
  let hint = "NVIDIA NIM";
  if (lower.includes("lightning")) hint = "Ultra rápido (Lightning)";
  else if (lower.includes("bolt")) hint = "Ligero y veloz (Bolt)";
  else if (lower.includes("ultra")) hint = "Máxima potencia (Ultra)";
  else if (lower.includes("super")) hint = "Equilibrado (Super)";
  else if (lower.includes("nano")) hint = "Rápido y eficiente (Nano)";
  else if (lower.includes("r1") || lower.includes("reason")) hint = "Razonamiento";

  return { id, label: shortName, hint, provider: "nvidia" };
}

export function curateNvidiaModels(rawIds: string[]): ModelOption[] {
  const unique = [...new Set(rawIds.filter((id) => Boolean(id) && !NON_CHAT_MODEL_RE.test(id)))];
  const sorted = unique.sort((a, b) => {
    const diff = scoreNvidiaModel(b) - scoreNvidiaModel(a);
    return diff !== 0 ? diff : a.localeCompare(b);
  });

  const curated = sorted.slice(0, 12).map(formatNvidiaModelOption);
  const envModel = process.env.NVIDIA_MODEL?.trim();
  if (envModel && !curated.some((m) => m.id === envModel)) {
    curated.unshift({
      id: envModel,
      label: envModel.split("/").pop() || envModel,
      hint: "Personalizado (.env)",
      provider: "nvidia",
    });
  }
  return curated;
}

export async function getLiveNvidiaModels(forceRefresh = false): Promise<ModelOption[]> {
  if (!forceRefresh && cachedNvidiaModels && cachedNvidiaModels.expiresAt > Date.now()) {
    return cachedNvidiaModels.models;
  }

  const apiKey = process.env.NVIDIA_API_KEY?.trim();
  if (!apiKey) {
    return NVIDIA_MODEL_OPTIONS;
  }

  const baseUrl = (process.env.NVIDIA_BASE_URL?.trim() || DEFAULT_NVIDIA_BASE_URL).replace(
    /\/+$/,
    ""
  );

  try {
    const res = await fetch(`${baseUrl}/models`, {
      headers: { Authorization: `Bearer ${apiKey}` },
      signal: AbortSignal.timeout(5000),
    });

    if (!res.ok) {
      return NVIDIA_MODEL_OPTIONS;
    }

    const payload = (await res.json()) as { data?: Array<{ id?: string }> };
    const ids = (payload.data || [])
      .map((m) => (typeof m.id === "string" ? m.id.trim() : ""))
      .filter(Boolean);

    const curated = curateNvidiaModels(ids);
    if (curated.length > 0) {
      cachedNvidiaModels = {
        expiresAt: Date.now() + MODEL_CACHE_TTL_MS,
        models: curated,
      };
      return curated;
    }
  } catch (err) {
    console.warn("Could not fetch live NVIDIA NIM model catalog; using defaults:", err);
  }

  return NVIDIA_MODEL_OPTIONS;
}

export interface OpenAiMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface OpenAiTool {
  type: "function";
  function: {
    name: string;
    description: string;
    parameters: {
      type: "object";
      properties: Record<string, { type: string; description?: string }>;
      required?: string[];
    };
  };
}

export interface NvidiaChatParams {
  model: string;
  systemInstruction: string;
  history: Content[];
  message: string;
  allowTools: boolean;
  includeGeminiMediaTools: boolean;
  signal?: AbortSignal;
}

export interface NvidiaChatResult {
  text: string;
  functionCalls: FunctionCall[];
}

export class NvidiaApiError extends Error {
  constructor(
    public status: number,
    public errorType: ClassifiedError["errorType"],
    message: string
  ) {
    super(message);
    this.name = "NvidiaApiError";
  }
}

function getNvidiaConfig() {
  const apiKey = process.env.NVIDIA_API_KEY?.trim();
  if (!apiKey) {
    throw new NvidiaApiError(
      400,
      "API_KEY",
      "La clave NVIDIA_API_KEY no está configurada, Señor. Agréguela en su archivo .env."
    );
  }
  const baseUrl = (process.env.NVIDIA_BASE_URL?.trim() || DEFAULT_NVIDIA_BASE_URL).replace(
    /\/+$/,
    ""
  );
  return { apiKey, baseUrl };
}

export function buildNvidiaMessages(
  systemInstruction: string,
  history: Content[],
  message: string
): OpenAiMessage[] {
  const messages: OpenAiMessage[] = [{ role: "system", content: systemInstruction }];

  for (const turn of history) {
    const text = (turn.parts || [])
      .map((p) => (typeof p.text === "string" ? p.text : ""))
      .join("\n")
      .trim();
    if (!text) continue;
    messages.push({
      role: turn.role === "model" ? "assistant" : "user",
      content: text,
    });
  }

  messages.push({ role: "user", content: message });
  return messages;
}

export function buildNvidiaTools(includeGeminiMediaTools: boolean): OpenAiTool[] {
  const allowedNames = includeGeminiMediaTools
    ? new Set(["generate_image", "generate_video", "search_gmail", "open_map"])
    : new Set(["search_gmail", "open_map"]);

  return JARVIS_TOOLS.filter((t) => t.name && allowedNames.has(t.name)).map((tool) => {
    const rawProps = (tool.parameters?.properties || {}) as Record<
      string,
      { description?: string }
    >;
    const properties: Record<string, { type: string; description?: string }> = {};
    for (const [key, val] of Object.entries(rawProps)) {
      properties[key] = {
        type: "string",
        ...(val?.description ? { description: val.description } : {}),
      };
    }

    return {
      type: "function",
      function: {
        name: tool.name!,
        description: tool.description || "",
        parameters: {
          type: "object",
          properties,
          ...(tool.parameters?.required ? { required: tool.parameters.required } : {}),
        },
      },
    };
  });
}

function modelSupportsTools(model: string): boolean {
  const lower = model.toLowerCase();
  return !lower.includes("deepseek-r1");
}

export function stripThinkTags(text: string): string {
  return text.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
}

function extractNvidiaErrorDetail(bodyText: string): string {
  if (!bodyText.trim()) return "";
  try {
    const parsed = JSON.parse(bodyText) as {
      detail?: unknown;
      title?: unknown;
      message?: unknown;
      error?: { message?: unknown } | string;
    };
    const candidates = [
      typeof parsed.error === "object" && parsed.error ? parsed.error.message : parsed.error,
      parsed.detail,
      parsed.message,
      parsed.title,
    ];
    for (const c of candidates) {
      if (typeof c === "string" && c.trim()) {
        return c.trim().slice(0, 180);
      }
    }
  } catch {
    // Plain text error body
  }
  return bodyText.trim().slice(0, 180);
}

export function classifyNvidiaHttpError(
  status: number,
  bodyText: string,
  model: string
): NvidiaApiError {
  const lower = bodyText.toLowerCase();
  const detail = extractNvidiaErrorDetail(bodyText);

  if (status === 401 || status === 403 || lower.includes("unauthorized") || lower.includes("api key")) {
    return new NvidiaApiError(
      400,
      "API_KEY",
      "La clave NVIDIA_API_KEY no es válida o no tiene permisos para este modelo, Señor. Verifique su archivo .env."
    );
  }
  if (status === 429 || lower.includes("rate limit") || lower.includes("quota")) {
    return new NvidiaApiError(
      429,
      "QUOTA",
      "Señor, se ha alcanzado el límite de peticiones de NVIDIA NIM. Intente nuevamente en unos momentos."
    );
  }
  if (status === 404 || status === 410 || lower.includes("not found") || lower.includes("end of life")) {
    return new NvidiaApiError(
      400,
      "UNKNOWN",
      `Señor, el modelo "${model}" ya no está disponible en NVIDIA NIM${detail ? ` (${detail})` : ""}. Seleccione otro modelo en el selector.`
    );
  }
  if (status >= 500) {
    return new NvidiaApiError(
      502,
      "NETWORK",
      "Señor, los servidores de NVIDIA NIM presentan una interrupción temporal."
    );
  }
  return new NvidiaApiError(
    status >= 400 && status < 600 ? status : 500,
    "UNKNOWN",
    detail
      ? `Señor, NVIDIA NIM devolvió un error (${status}): ${detail}`
      : `Señor, NVIDIA NIM devolvió un error (${status}) al procesar la solicitud.`
  );
}

function parseToolArgs(rawArgs: string): Record<string, unknown> {
  if (!rawArgs.trim()) return {};
  try {
    const parsed = JSON.parse(rawArgs) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

async function fetchNvidiaCompletions(
  baseUrl: string,
  apiKey: string,
  body: Record<string, unknown>,
  stream: boolean,
  signal?: AbortSignal
): Promise<globalThis.Response> {
  const doPost = async (payload: Record<string, unknown>) => {
    try {
      return await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
          ...(stream ? { Accept: "text/event-stream" } : {}),
        },
        body: JSON.stringify(payload),
        signal,
      });
    } catch (err) {
      console.error("NVIDIA NIM network error:", err);
      throw new NvidiaApiError(
        502,
        "NETWORK",
        "Señor, no se pudo establecer conexión con los servidores de NVIDIA NIM."
      );
    }
  };

  let res = await doPost(body);

  // Some NVIDIA NIM deployments reject `tools` (especially with streaming) with 400/422.
  // Retry cleanly without tools so chat keeps working seamlessly.
  if ((res.status === 400 || res.status === 422) && "tools" in body) {
    const firstErr = await res.text().catch(() => "");
    console.warn(
      `NVIDIA NIM rejected tools (${res.status}) for ${String(body.model)}; retrying without tools:`,
      firstErr.slice(0, 300)
    );
    const { tools: _ignoredTools, ...fallbackBody } = body;
    void _ignoredTools;
    res = await doPost(fallbackBody);
  }

  return res;
}

export async function sendNvidiaChat(params: NvidiaChatParams): Promise<NvidiaChatResult> {
  const { apiKey, baseUrl } = getNvidiaConfig();
  const useTools = params.allowTools && modelSupportsTools(params.model);
  const tools = useTools ? buildNvidiaTools(params.includeGeminiMediaTools) : [];

  const body: Record<string, unknown> = {
    model: params.model,
    messages: buildNvidiaMessages(params.systemInstruction, params.history, params.message),
    temperature: 0.5,
    max_tokens: 1024,
    stream: false,
    ...(tools.length > 0 ? { tools } : {}),
  };

  const res = await fetchNvidiaCompletions(baseUrl, apiKey, body, false, params.signal);

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    console.error("NVIDIA NIM HTTP Error:", res.status, errText.slice(0, 500));
    throw classifyNvidiaHttpError(res.status, errText, params.model);
  }

  const data = (await res.json()) as {
    choices?: Array<{
      message?: {
        content?: string | null;
        tool_calls?: Array<{
          function?: { name?: string; arguments?: string };
        }>;
      };
    }>;
  };

  const msg = data.choices?.[0]?.message;
  const functionCalls: FunctionCall[] = (msg?.tool_calls || [])
    .filter((tc) => Boolean(tc.function?.name))
    .map((tc) => ({
      name: tc.function!.name!,
      args: parseToolArgs(tc.function?.arguments || "{}"),
    }));

  const text = stripThinkTags(msg?.content || "");
  return { text, functionCalls };
}

export interface StreamedToolAccumulator {
  name: string;
  arguments: string;
}

export function parseNvidiaSseDataLine(line: string): {
  done?: boolean;
  textDelta?: string;
  toolCallDeltas?: Array<{ index: number; name?: string; arguments?: string }>;
} | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("data:")) return null;
  const payload = trimmed.slice(5).trim();
  if (!payload) return null;
  if (payload === "[DONE]") return { done: true };

  try {
    const parsed = JSON.parse(payload) as {
      choices?: Array<{
        delta?: {
          content?: string | null;
          tool_calls?: Array<{
            index?: number;
            function?: { name?: string; arguments?: string };
          }>;
        };
      }>;
    };

    const delta = parsed.choices?.[0]?.delta;
    if (!delta) return null;

    const toolCallDeltas = delta.tool_calls?.map((tc) => ({
      index: typeof tc.index === "number" ? tc.index : 0,
      name: tc.function?.name,
      arguments: tc.function?.arguments,
    }));

    return {
      textDelta: typeof delta.content === "string" ? delta.content : undefined,
      toolCallDeltas: toolCallDeltas && toolCallDeltas.length > 0 ? toolCallDeltas : undefined,
    };
  } catch {
    return null;
  }
}

export async function streamNvidiaChat(
  params: NvidiaChatParams,
  onDelta: (chunkText: string) => void
): Promise<NvidiaChatResult> {
  const { apiKey, baseUrl } = getNvidiaConfig();
  const useTools = params.allowTools && modelSupportsTools(params.model);
  const tools = useTools ? buildNvidiaTools(params.includeGeminiMediaTools) : [];

  const body: Record<string, unknown> = {
    model: params.model,
    messages: buildNvidiaMessages(params.systemInstruction, params.history, params.message),
    temperature: 0.5,
    max_tokens: 1024,
    stream: true,
    ...(tools.length > 0 ? { tools } : {}),
  };

  const res = await fetchNvidiaCompletions(baseUrl, apiKey, body, true, params.signal);

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => "");
    console.error("NVIDIA NIM Stream HTTP Error:", res.status, errText.slice(0, 500));
    throw classifyNvidiaHttpError(res.status, errText, params.model);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let fullText = "";
  let insideThink = false;
  const toolAcc = new Map<number, StreamedToolAccumulator>();

  const emitVisibleText = (chunk: string) => {
    let remaining = chunk;
    while (remaining.length > 0) {
      if (insideThink) {
        const endIdx = remaining.indexOf("</think>");
        if (endIdx === -1) return;
        insideThink = false;
        remaining = remaining.slice(endIdx + 8);
      } else {
        const startIdx = remaining.indexOf("<think>");
        if (startIdx === -1) {
          fullText += remaining;
          onDelta(remaining);
          return;
        }
        const before = remaining.slice(0, startIdx);
        if (before) {
          fullText += before;
          onDelta(before);
        }
        insideThink = true;
        remaining = remaining.slice(startIdx + 7);
      }
    }
  };

  const handleLine = (line: string) => {
    const parsed = parseNvidiaSseDataLine(line);
    if (!parsed || parsed.done) return;

    if (parsed.toolCallDeltas) {
      for (const tc of parsed.toolCallDeltas) {
        const existing = toolAcc.get(tc.index) || { name: "", arguments: "" };
        if (tc.name) existing.name += tc.name;
        if (tc.arguments) existing.arguments += tc.arguments;
        toolAcc.set(tc.index, existing);
      }
    }

    if (parsed.textDelta && toolAcc.size === 0) {
      emitVisibleText(parsed.textDelta);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let nlIdx = buffer.indexOf("\n");
    while (nlIdx !== -1) {
      const line = buffer.slice(0, nlIdx);
      buffer = buffer.slice(nlIdx + 1);
      handleLine(line);
      nlIdx = buffer.indexOf("\n");
    }
  }

  if (buffer.trim()) {
    handleLine(buffer);
  }

  const functionCalls: FunctionCall[] = [...toolAcc.entries()]
    .sort(([a], [b]) => a - b)
    .filter(([, v]) => Boolean(v.name))
    .map(([, v]) => ({
      name: v.name,
      args: parseToolArgs(v.arguments),
    }));

  return { text: fullText.trim(), functionCalls };
}
