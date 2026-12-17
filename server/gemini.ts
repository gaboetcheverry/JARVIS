import { GoogleGenAI, type Content } from "@google/genai";
import { LIMITS, PAID_ONLY_MODELS } from "./config.ts";

let aiClient: GoogleGenAI | null = null;
let v1BetaAiClient: GoogleGenAI | null = null;

export function getAiClient(apiVersion?: string): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    const err = new Error("API key not configured") as Error & { status?: number };
    err.status = 400;
    throw err;
  }

  if (apiVersion === "v1beta") {
    if (!v1BetaAiClient) {
      v1BetaAiClient = new GoogleGenAI({ apiKey, apiVersion: "v1beta" });
    }
    return v1BetaAiClient;
  }

  if (!aiClient) {
    aiClient = new GoogleGenAI({ apiKey });
  }
  return aiClient;
}

interface ChatHistoryEntry {
  role: "user" | "jarvis";
  text: string;
}

export function normalizeHistory(rawHistory: unknown): Content[] {
  if (!Array.isArray(rawHistory)) return [];

  const recentItems = rawHistory.slice(-LIMITS.MAX_HISTORY_TURNS);
  const normalized: Content[] = [];

  for (const item of recentItems) {
    if (
      !item ||
      typeof item !== "object" ||
      typeof (item as ChatHistoryEntry).text !== "string" ||
      !(item as ChatHistoryEntry).text.trim()
    ) {
      continue;
    }

    const role = (item as ChatHistoryEntry).role === "jarvis" ? "model" : "user";
    const text = (item as ChatHistoryEntry).text
      .trim()
      .slice(0, LIMITS.MAX_HISTORY_TURN_LENGTH);

    if (normalized.length === 0 && role !== "user") {
      continue;
    }

    const last = normalized[normalized.length - 1];
    if (last && last.role === role) {
      last.parts = [{ text: `${last.parts?.[0]?.text ?? ""}\n${text}` }];
    } else {
      normalized.push({ role, parts: [{ text }] });
    }
  }

  if (normalized.length > 0 && normalized[normalized.length - 1].role === "user") {
    normalized.pop();
  }

  return normalized;
}

export interface ClassifiedError {
  status: number;
  errorType: "NETWORK" | "QUOTA" | "API_KEY" | "SAFETY" | "UNKNOWN";
  message: string;
}

export function classifyGeminiError(
  error: unknown,
  modelName?: string
): ClassifiedError {
  const errObj = error as { message?: string; status?: number; code?: number };
  const message = errObj?.message || "";
  const lower = message.toLowerCase();
  const status = errObj?.status || errObj?.code;
  const isPaidModel = modelName ? PAID_ONLY_MODELS.has(modelName) : false;

  if (
    lower.includes("api key not valid") ||
    lower.includes("api_key_invalid") ||
    lower.includes("api key not configured") ||
    status === 401 ||
    status === 403 ||
    lower.includes("permission_denied")
  ) {
    return {
      status: 400,
      errorType: "API_KEY",
      message:
        "La clave GEMINI_API_KEY no es válida, no está configurada o no tiene permisos para este modelo, Señor. Verifique sus variables de entorno.",
    };
  }

  if (
    lower.includes("quota exceeded") ||
    lower.includes("resource_exhausted") ||
    lower.includes("429") ||
    status === 429
  ) {
    return {
      status: 429,
      errorType: "QUOTA",
      message: isPaidModel
        ? `Señor, el modelo ${modelName} requiere facturación habilitada o ha alcanzado la cuota permitida.`
        : "Señor, hemos excedido la cuota de peticiones permitida. Intente nuevamente en unos momentos.",
    };
  }

  if (lower.includes("safety") || lower.includes("blocked")) {
    return {
      status: 400,
      errorType: "SAFETY",
      message: "Señor, los protocolos de seguridad han bloqueado esta respuesta.",
    };
  }

  if (
    lower.includes("fetch") ||
    lower.includes("network") ||
    lower.includes("econnreset") ||
    lower.includes("etimedout") ||
    lower.includes("enotfound")
  ) {
    return {
      status: 502,
      errorType: "NETWORK",
      message: "Señor, parece que hay una interrupción en la red de comunicaciones.",
    };
  }

  return {
    status: status && status >= 400 && status < 600 ? status : 500,
    errorType: "UNKNOWN",
    message: "Señor, ha ocurrido un error imprevisto en mis sistemas centrales.",
  };
}

function isTransientError(error: unknown): boolean {
  const errObj = error as { message?: string; status?: number; code?: number };
  const status = errObj?.status || errObj?.code;
  const lower = (errObj?.message || "").toLowerCase();
  return (
    status === 429 ||
    status === 500 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    lower.includes("econnreset") ||
    lower.includes("etimedout") ||
    lower.includes("unavailable")
  );
}

export async function withRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      if (attempt < maxAttempts && isTransientError(error)) {
        const errObj = error as { status?: number; code?: number };
        const delayMs = (errObj?.status || errObj?.code) === 429 ? 1000 : 400 * attempt;
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw error;
    }
  }
  throw lastError;
}

export function ensureWavBuffer(rawBuffer: Buffer, sampleRate = 24000): Buffer {
  if (
    rawBuffer.length >= 12 &&
    rawBuffer.subarray(0, 4).toString("ascii") === "RIFF" &&
    rawBuffer.subarray(8, 12).toString("ascii") === "WAVE"
  ) {
    return rawBuffer;
  }

  const header = Buffer.alloc(44);
  const dataLength = rawBuffer.length;
  header.write("RIFF", 0, "ascii");
  header.writeUInt32LE(36 + dataLength, 4);
  header.write("WAVE", 8, "ascii");
  header.write("fmt ", 12, "ascii");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36, "ascii");
  header.writeUInt32LE(dataLength, 40);

  return Buffer.concat([header, rawBuffer]);
}

export interface SearchSource {
  title: string;
  uri: string;
}

export function extractGroundingSources(response: {
  candidates?: Array<{
    groundingMetadata?: {
      groundingChunks?: Array<{
        web?: { uri?: string; title?: string };
      }>;
    };
  }>;
}): SearchSource[] {
  const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
  const seen = new Set<string>();
  const sources: SearchSource[] = [];

  for (const chunk of chunks) {
    const uri = chunk?.web?.uri;
    if (uri && !seen.has(uri)) {
      seen.add(uri);
      sources.push({
        uri,
        title: chunk.web?.title || uri,
      });
    }
  }
  return sources;
}

export function extractVideoUrl(interaction: {
  status?: string;
  output_video?: { data?: string; mime_type?: string; uri?: string };
}): string | undefined {
  if (interaction.status !== "completed" || !interaction.output_video) {
    return undefined;
  }
  if (interaction.output_video.data) {
    const mime = interaction.output_video.mime_type || "video/mp4";
    return `data:${mime};base64,${interaction.output_video.data}`;
  }
  if (interaction.output_video.uri) {
    return interaction.output_video.uri;
  }
  return undefined;
}

export async function generateImageInternal(params: {
  prompt: string;
  imageBase64?: string;
  imageMimeType?: string;
  aspectRatio?: string;
  imageSize?: string;
  useSearch?: boolean;
}) {
  const validRatios = new Set(["1:1", "3:4", "4:3", "9:16", "16:9", "1:4", "4:1"]);
  const validSizes = new Set(["1K", "2K", "4K"]);
  const safeRatio =
    params.aspectRatio && validRatios.has(params.aspectRatio)
      ? params.aspectRatio
      : "1:1";
  const safeSize =
    params.imageSize && validSizes.has(params.imageSize) ? params.imageSize : "1K";

  const parts: Array<
    { text: string } | { inlineData: { data: string; mimeType: string } }
  > = [];

  if (params.imageBase64 && params.imageBase64.trim()) {
    parts.push({
      inlineData: {
        data: params.imageBase64.trim(),
        mimeType:
          params.imageMimeType && params.imageMimeType.trim()
            ? params.imageMimeType.trim()
            : "image/png",
      },
    });
  }

  parts.push({ text: params.prompt.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH) });

  const ai = getAiClient("v1beta");
  const enableSearch = Boolean(params.useSearch);

  const response = await withRetry(async () => {
    return ai.models.generateContent({
      model: "gemini-nano-banana-2.1",
      contents: { parts },
      config: {
        imageConfig: {
          aspectRatio: safeRatio,
          imageSize: safeSize,
        },
        ...(enableSearch
          ? {
              tools: [
                {
                  googleSearch: {
                    searchTypes: {
                      webSearch: {},
                      imageSearch: {},
                    },
                  },
                },
              ],
            }
          : {}),
      },
    });
  });

  let imageUrl: string | null = null;
  let textOutput = "";

  for (const part of response.candidates?.[0]?.content?.parts ?? []) {
    if (part.inlineData?.data && !imageUrl) {
      const mime = part.inlineData.mimeType || "image/png";
      imageUrl = `data:${mime};base64,${part.inlineData.data}`;
    } else if (part.text) {
      textOutput += (textOutput ? "\n" : "") + part.text;
    }
  }

  return {
    imageUrl,
    text: textOutput,
    sources: enableSearch ? extractGroundingSources(response) : [],
  };
}
