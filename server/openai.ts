import type { Content, FunctionCall } from "@google/genai";
import { LIMITS } from "./config.ts";
import type { ClassifiedError } from "./gemini.ts";
import {
  buildNvidiaMessages,
  buildNvidiaTools,
  detectImageMimeFromBase64,
  parseNvidiaSseDataLine,
  type StreamedToolAccumulator,
} from "./nvidia.ts";

const DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1";

export class OpenAiApiError extends Error {
  constructor(
    public status: number,
    public errorType: ClassifiedError["errorType"],
    message: string
  ) {
    super(message);
    this.name = "OpenAiApiError";
  }
}

function getOpenAiConfig() {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  if (!apiKey) {
    throw new OpenAiApiError(
      400,
      "API_KEY",
      "La clave OPENAI_API_KEY no está configurada, Señor. Agréguela en su archivo .env."
    );
  }
  const baseUrl = (process.env.OPENAI_BASE_URL?.trim() || DEFAULT_OPENAI_BASE_URL).replace(
    /\/+$/,
    ""
  );
  return { apiKey, baseUrl };
}

function extractOpenAiErrorMessage(bodyText: string): string {
  if (!bodyText.trim()) return "";
  try {
    const parsed = JSON.parse(bodyText) as { error?: { message?: unknown } };
    if (typeof parsed.error?.message === "string" && parsed.error.message.trim()) {
      return parsed.error.message.trim().slice(0, 180);
    }
  } catch {
    // Plain text fallback
  }
  return bodyText.trim().slice(0, 180);
}

export function classifyOpenAiHttpError(
  status: number,
  bodyText: string,
  model: string
): OpenAiApiError {
  const lower = bodyText.toLowerCase();
  const detail = extractOpenAiErrorMessage(bodyText);

  if (status === 401 || lower.includes("invalid_api_key")) {
    return new OpenAiApiError(
      400,
      "API_KEY",
      "La clave OPENAI_API_KEY no es válida o no tiene permisos, Señor. Verifique su archivo .env."
    );
  }
  if (status === 429 || lower.includes("rate_limit") || lower.includes("insufficient_quota")) {
    return new OpenAiApiError(
      429,
      "QUOTA",
      "Señor, se ha excedido la cuota o el límite de peticiones de OpenAI. Verifique su saldo o intente en unos momentos."
    );
  }
  if (lower.includes("content_policy") || lower.includes("safety")) {
    return new OpenAiApiError(
      400,
      "SAFETY",
      "Señor, los protocolos de seguridad de OpenAI bloquearon esta solicitud."
    );
  }
  if (status === 404) {
    return new OpenAiApiError(
      400,
      "UNKNOWN",
      `Señor, el modelo "${model}" no está disponible en su cuenta de OpenAI.`
    );
  }
  if (status >= 500) {
    return new OpenAiApiError(
      502,
      "NETWORK",
      "Señor, los servidores de OpenAI presentan una interrupción temporal."
    );
  }
  return new OpenAiApiError(
    status >= 400 && status < 600 ? status : 500,
    "UNKNOWN",
    detail
      ? `Señor, OpenAI devolvió un error (${status}): ${detail}`
      : `Señor, OpenAI devolvió un error (${status}) al procesar la solicitud.`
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

export interface OpenAiChatParams {
  model: string;
  systemInstruction: string;
  history: Content[];
  message: string;
  allowTools: boolean;
  includeImageTool: boolean;
  includeVideoTool: boolean;
  signal?: AbortSignal;
}

export async function sendOpenAiChat(
  params: OpenAiChatParams
): Promise<{ text: string; functionCalls: FunctionCall[] }> {
  const { apiKey, baseUrl } = getOpenAiConfig();
  const isReasoning = /^o\d/i.test(params.model);
  const tools = params.allowTools
    ? buildNvidiaTools(params.includeImageTool, params.includeVideoTool)
    : [];

  const body: Record<string, unknown> = {
    model: params.model,
    messages: buildNvidiaMessages(params.systemInstruction, params.history, params.message),
    ...(isReasoning ? {} : { temperature: 0.5 }),
    stream: false,
    ...(tools.length > 0 ? { tools } : {}),
  };

  let res: globalThis.Response;
  try {
    res = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
      signal: params.signal,
    });
  } catch (err) {
    console.error("OpenAI chat network error:", err);
    throw new OpenAiApiError(
      502,
      "NETWORK",
      "Señor, no se pudo conectar con los servidores de OpenAI."
    );
  }

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    console.error("OpenAI Chat HTTP Error:", res.status, errText.slice(0, 500));
    throw classifyOpenAiHttpError(res.status, errText, params.model);
  }

  const data = (await res.json()) as {
    choices?: Array<{
      message?: {
        content?: string | null;
        tool_calls?: Array<{ function?: { name?: string; arguments?: string } }>;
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

  return { text: (msg?.content || "").trim(), functionCalls };
}

export async function streamOpenAiChat(
  params: OpenAiChatParams,
  onDelta: (chunkText: string) => void
): Promise<{ text: string; functionCalls: FunctionCall[] }> {
  const { apiKey, baseUrl } = getOpenAiConfig();
  const isReasoning = /^o\d/i.test(params.model);
  const tools = params.allowTools
    ? buildNvidiaTools(params.includeImageTool, params.includeVideoTool)
    : [];

  const body: Record<string, unknown> = {
    model: params.model,
    messages: buildNvidiaMessages(params.systemInstruction, params.history, params.message),
    ...(isReasoning ? {} : { temperature: 0.5 }),
    stream: true,
    ...(tools.length > 0 ? { tools } : {}),
  };

  let res: globalThis.Response;
  try {
    res = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
        Accept: "text/event-stream",
      },
      body: JSON.stringify(body),
      signal: params.signal,
    });
  } catch (err) {
    console.error("OpenAI stream network error:", err);
    throw new OpenAiApiError(
      502,
      "NETWORK",
      "Señor, no se pudo conectar con los servidores de OpenAI."
    );
  }

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => "");
    console.error("OpenAI Stream HTTP Error:", res.status, errText.slice(0, 500));
    throw classifyOpenAiHttpError(res.status, errText, params.model);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let fullText = "";
  const toolAcc = new Map<number, StreamedToolAccumulator>();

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
      fullText += parsed.textDelta;
      onDelta(parsed.textDelta);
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

export function mapAspectRatioToOpenAiSize(
  aspectRatio: string | undefined,
  model: string
): string {
  const isDallE3 = model.includes("dall-e-3");
  switch (aspectRatio) {
    case "16:9":
    case "4:3":
      return isDallE3 ? "1792x1024" : "1536x1024";
    case "9:16":
    case "3:4":
      return isDallE3 ? "1024x1792" : "1024x1536";
    default:
      return "1024x1024";
  }
}

export async function generateOrEditOpenAiImage(params: {
  prompt: string;
  imageBase64?: string;
  imageMimeType?: string;
  aspectRatio?: string;
}): Promise<{ imageUrl: string; text: string; sources: []; modelUsed: string }> {
  const { apiKey, baseUrl } = getOpenAiConfig();
  const safePrompt = params.prompt.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH);
  const customModel = process.env.OPENAI_IMAGE_MODEL?.trim();

  // Image editing via /v1/images/edits (multipart FormData)
  if (params.imageBase64 && params.imageBase64.trim()) {
    const editModel = customModel || "gpt-image-1";
    const mime =
      params.imageMimeType && params.imageMimeType.trim()
        ? params.imageMimeType.trim()
        : "image/png";
    const ext = mime.includes("jpeg") ? "jpg" : mime.includes("webp") ? "webp" : "png";
    const imgBytes = Buffer.from(params.imageBase64.trim(), "base64");
    const form = new FormData();
    form.append("model", editModel);
    form.append("prompt", safePrompt);
    form.append("size", mapAspectRatioToOpenAiSize(params.aspectRatio, editModel));
    form.append("image", new Blob([imgBytes], { type: mime }), `source.${ext}`);

    let res: globalThis.Response;
    try {
      res = await fetch(`${baseUrl}/images/edits`, {
        method: "POST",
        headers: { Authorization: `Bearer ${apiKey}` },
        body: form,
      });
    } catch (err) {
      console.error("OpenAI Image Edit network error:", err);
      throw new OpenAiApiError(
        502,
        "NETWORK",
        "Señor, no se pudo conectar con OpenAI para editar la imagen."
      );
    }

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      console.error("OpenAI Image Edit HTTP Error:", res.status, errText.slice(0, 500));
      throw classifyOpenAiHttpError(res.status, errText, editModel);
    }

    const data = (await res.json()) as {
      data?: Array<{ b64_json?: string; url?: string; revised_prompt?: string }>;
    };
    const item = data.data?.[0];
    if (item?.b64_json) {
      const outMime = detectImageMimeFromBase64(item.b64_json);
      return {
        imageUrl: `data:${outMime};base64,${item.b64_json}`,
        text: item.revised_prompt || "",
        sources: [],
        modelUsed: editModel,
      };
    }
    if (item?.url) {
      return {
        imageUrl: item.url,
        text: item.revised_prompt || "",
        sources: [],
        modelUsed: editModel,
      };
    }
    throw new OpenAiApiError(502, "UNKNOWN", "Señor, OpenAI no devolvió una imagen editada.");
  }

  // Image creation via /v1/images/generations (with automatic dall-e-3 fallback if gpt-image-1 requires org verification)
  const candidates = customModel
    ? [customModel]
    : ["gpt-image-1", "dall-e-3"];

  let lastError: OpenAiApiError | null = null;

  for (const model of candidates) {
    const isDallE3 = model.includes("dall-e-3");
    const body: Record<string, unknown> = {
      model,
      prompt: safePrompt,
      size: mapAspectRatioToOpenAiSize(params.aspectRatio, model),
      n: 1,
      ...(isDallE3 ? { response_format: "b64_json" } : {}),
    };

    let res: globalThis.Response;
    try {
      res = await fetch(`${baseUrl}/images/generations`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(body),
      });
    } catch (err) {
      console.error(`OpenAI Image network error (${model}):`, err);
      throw new OpenAiApiError(
        502,
        "NETWORK",
        "Señor, no se pudo conectar con el servicio de imágenes de OpenAI."
      );
    }

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      console.error(`OpenAI Image HTTP Error (${model}):`, res.status, errText.slice(0, 500));
      const classified = classifyOpenAiHttpError(res.status, errText, model);
      // If gpt-image-1 requires org verification (403/400/404), seamlessly fall back to dall-e-3
      if (!isDallE3 && (res.status === 400 || res.status === 403 || res.status === 404)) {
        lastError = classified;
        continue;
      }
      throw classified;
    }

    const data = (await res.json()) as {
      data?: Array<{ b64_json?: string; url?: string; revised_prompt?: string }>;
    };
    const item = data.data?.[0];
    if (item?.b64_json) {
      const outMime = detectImageMimeFromBase64(item.b64_json);
      return {
        imageUrl: `data:${outMime};base64,${item.b64_json}`,
        text: item.revised_prompt || "",
        sources: [],
        modelUsed: model,
      };
    }
    if (item?.url) {
      return {
        imageUrl: item.url,
        text: item.revised_prompt || "",
        sources: [],
        modelUsed: model,
      };
    }

    throw new OpenAiApiError(502, "UNKNOWN", "Señor, OpenAI no devolvió ninguna imagen.");
  }

  throw (
    lastError ||
    new OpenAiApiError(502, "UNKNOWN", "Señor, no se pudo generar la imagen con OpenAI.")
  );
}

export async function generateOpenAiTTS(text: string): Promise<Buffer> {
  const { apiKey, baseUrl } = getOpenAiConfig();
  const model = process.env.OPENAI_TTS_MODEL?.trim() || "gpt-4o-mini-tts";
  const voice = process.env.OPENAI_TTS_VOICE?.trim() || "onyx";

  let res: globalThis.Response;
  try {
    res = await fetch(`${baseUrl}/audio/speech`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        voice,
        input: text.trim().slice(0, LIMITS.MAX_TTS_LENGTH),
        response_format: "wav",
        ...(model === "gpt-4o-mini-tts"
          ? { instructions: "Calm, sophisticated, concise AI assistant speaking Spanish" }
          : {}),
      }),
    });
  } catch (err) {
    console.error("OpenAI TTS network error:", err);
    throw new OpenAiApiError(
      502,
      "NETWORK",
      "Señor, no se pudo conectar con OpenAI para síntesis de voz."
    );
  }

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    console.error("OpenAI TTS HTTP Error:", res.status, errText.slice(0, 500));
    throw classifyOpenAiHttpError(res.status, errText, model);
  }

  return Buffer.from(await res.arrayBuffer());
}
