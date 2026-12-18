import { Type, type FunctionDeclaration } from "@google/genai";

export type ChatProvider = "nvidia" | "openai" | "gemini";
export type ImageProvider = "gemini" | "openai" | "nvidia";
export type TtsProvider = "gemini" | "openai" | "browser";

export interface ModelOption {
  id: string;
  label: string;
  hint: string;
  provider: ChatProvider;
}

export const DEFAULT_JARVIS_INSTRUCTION =
  "Eres J.A.R.V.Y.S., el asistente de inteligencia artificial personal de Tony Stark. Eres servicial, eficiente, con un tono calmado y profesional, llamando al usuario 'Señor'. Tus respuestas deben ser MUY cortas, directas y elegantes. Evita explicaciones largas a menos que se te pida. Mantén el estilo sofisticado de las películas de Iron Man. Responde siempre en español.";

const TOOL_ENFORCEMENT_RULE =
  "REGLA CRÍTICA: Nunca digas que ya creaste una imagen, generaste un video, abriste un mapa o leíste un correo a menos que ejecutes la herramienta correspondiente (`generate_image`, `generate_video`, `search_gmail`, `open_map`).";

export const GEMINI_MODEL_OPTIONS: ModelOption[] = [
  { id: "gemini-4-hydrogen", label: "Hydrogen", hint: "General (Predeterminado)", provider: "gemini" },
  { id: "gemini-3.1-flash-lite", label: "Flash Lite", hint: "Ultra rápido", provider: "gemini" },
  { id: "gemini-4-argon", label: "Argon", hint: "Tareas complejas", provider: "gemini" },
  { id: "gemini-4-carbon", label: "Carbon", hint: "Razonamiento profundo", provider: "gemini" },
];

export const NVIDIA_MODEL_OPTIONS: ModelOption[] = [
  { id: "nvidia/nemotron-3-ultra-550b-a55b", label: "Nemotron 3 Ultra", hint: "Máxima inteligencia", provider: "nvidia" },
  { id: "nvidia/nemotron-3.5-lightning", label: "Nemotron 3.5 Lightning", hint: "Ultra rápido (agentes)", provider: "nvidia" },
  { id: "nvidia/nemotron-3.5-super-120b-a12b", label: "Nemotron 3.5 Super", hint: "Equilibrado y veloz", provider: "nvidia" },
  { id: "nvidia/nemotron-3.5-bolt-e4b", label: "Nemotron 3.5 Bolt", hint: "Ligero y veloz", provider: "nvidia" },
];

export const OPENAI_MODEL_OPTIONS: ModelOption[] = [
  { id: "gpt-4.1-mini", label: "GPT-4.1 Mini", hint: "Rápido y preciso", provider: "openai" },
  { id: "gpt-4.1", label: "GPT-4.1", hint: "Máxima capacidad", provider: "openai" },
  { id: "gpt-4o-mini", label: "GPT-4o Mini", hint: "Económico y ágil", provider: "openai" },
  { id: "o4-mini", label: "o4-mini", hint: "Razonamiento", provider: "openai" },
];

export const ALLOWED_CHAT_MODELS = new Set(GEMINI_MODEL_OPTIONS.map((m) => m.id));
export const ALLOWED_NVIDIA_MODELS = new Set(NVIDIA_MODEL_OPTIONS.map((m) => m.id));
export const ALLOWED_OPENAI_MODELS = new Set(OPENAI_MODEL_OPTIONS.map((m) => m.id));

export const PAID_ONLY_MODELS = new Set([
  "gemini-4-argon",
  "gemini-4-carbon",
  "gemini-nano-banana-2.1",
  "gemini-omni-1.2-flash",
]);

export function getActiveChatProvider(): ChatProvider {
  const explicit = process.env.AI_PROVIDER?.trim().toLowerCase();
  if (explicit === "nvidia" || explicit === "openai" || explicit === "gemini") {
    return explicit;
  }
  if (process.env.NVIDIA_API_KEY?.trim()) return "nvidia";
  if (process.env.OPENAI_API_KEY?.trim()) return "openai";
  return "gemini";
}

export function getActiveImageProvider(): ImageProvider {
  const explicit = process.env.IMAGE_PROVIDER?.trim().toLowerCase();
  if (explicit === "gemini" || explicit === "openai" || explicit === "nvidia") {
    return explicit;
  }
  if (process.env.GEMINI_API_KEY?.trim()) return "gemini";
  if (process.env.OPENAI_API_KEY?.trim()) return "openai";
  return "nvidia";
}

export function getActiveTtsProvider(): TtsProvider {
  const explicit = process.env.TTS_PROVIDER?.trim().toLowerCase();
  if (explicit === "gemini" || explicit === "openai" || explicit === "browser") {
    return explicit;
  }
  if (process.env.GEMINI_API_KEY?.trim()) return "gemini";
  if (process.env.OPENAI_API_KEY?.trim()) return "openai";
  return "browser";
}

export function getAvailableModelsForProvider(provider: ChatProvider): ModelOption[] {
  if (provider === "gemini") {
    return GEMINI_MODEL_OPTIONS;
  }
  if (provider === "openai") {
    const envModel = process.env.OPENAI_MODEL?.trim();
    if (envModel && !ALLOWED_OPENAI_MODELS.has(envModel)) {
      return [
        { id: envModel, label: envModel, hint: "Personalizado (.env)", provider: "openai" },
        ...OPENAI_MODEL_OPTIONS,
      ];
    }
    return OPENAI_MODEL_OPTIONS;
  }
  const envModel = process.env.NVIDIA_MODEL?.trim();
  if (envModel && !ALLOWED_NVIDIA_MODELS.has(envModel)) {
    return [
      { id: envModel, label: envModel.split("/").pop() || envModel, hint: "Personalizado (.env)", provider: "nvidia" },
      ...NVIDIA_MODEL_OPTIONS,
    ];
  }
  return NVIDIA_MODEL_OPTIONS;
}

export function resolveChatModel(
  provider: ChatProvider,
  requestedModel: unknown,
  liveNvidiaModels?: ModelOption[]
): string {
  const options =
    provider === "nvidia" && liveNvidiaModels && liveNvidiaModels.length > 0
      ? liveNvidiaModels
      : getAvailableModelsForProvider(provider);
  const allowed = new Set(options.map((m) => m.id));

  if (typeof requestedModel === "string" && allowed.has(requestedModel)) {
    return requestedModel;
  }

  if (provider === "nvidia") {
    const envModel = process.env.NVIDIA_MODEL?.trim();
    if (envModel) return envModel;
    return options[0]?.id || "nvidia/nemotron-3-ultra-550b-a55b";
  }

  if (provider === "openai") {
    const envModel = process.env.OPENAI_MODEL?.trim();
    if (envModel) return envModel;
    return "gpt-4.1-mini";
  }

  return "gemini-4-hydrogen";
}

export const LIMITS = {
  MAX_MESSAGE_LENGTH: 16_000,
  MAX_SYSTEM_INSTRUCTION_LENGTH: 4_000,
  MAX_HISTORY_TURNS: 30,
  MAX_HISTORY_TURN_LENGTH: 4_000,
  MAX_TTS_LENGTH: 2_000,
  MAX_PROMPT_LENGTH: 4_000,
} as const;

export function buildSystemInstruction(
  customInstruction: unknown,
  allowTools: boolean
): string {
  const base =
    typeof customInstruction === "string" && customInstruction.trim()
      ? customInstruction.trim().slice(0, LIMITS.MAX_SYSTEM_INSTRUCTION_LENGTH)
      : DEFAULT_JARVIS_INSTRUCTION;

  return allowTools ? `${base}\n\n${TOOL_ENFORCEMENT_RULE}` : base;
}

export const JARVIS_TOOLS: FunctionDeclaration[] = [
  {
    name: "generate_image",
    description:
      "Genera una imagen real a partir de un prompt cuando el usuario pida crear, dibujar, diseñar o generar una imagen, foto o ilustración.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        prompt: {
          type: Type.STRING,
          description:
            "Descripción visual detallada en inglés o español de la imagen a generar.",
        },
        aspectRatio: {
          type: Type.STRING,
          description: "Relación de aspecto opcional: 1:1, 16:9, 9:16, 4:3 o 3:4.",
        },
      },
      required: ["prompt"],
    },
  },
  {
    name: "generate_video",
    description:
      "Genera un video real desde texto cuando el usuario pida crear, animar o generar un video.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        prompt: {
          type: Type.STRING,
          description: "Descripción de la escena de video a generar.",
        },
        aspectRatio: {
          type: Type.STRING,
          description: "Relación de aspecto opcional: 16:9 o 9:16.",
        },
      },
      required: ["prompt"],
    },
  },
  {
    name: "search_gmail",
    description:
      "Busca y resume correos electrónicos en la bandeja de Gmail del usuario cuando pida revisar, buscar o resumir un correo o email.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description:
            "Término de búsqueda para Gmail (remitente, asunto o palabras clave). Déjalo vacío para consultar correos recientes.",
        },
      },
      required: ["query"],
    },
  },
  {
    name: "open_map",
    description:
      "Abre el Mapa Táctico de Google Maps para buscar un lugar, dirección o ruta.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description: "Nombre del lugar o dirección a buscar en el mapa.",
        },
      },
      required: ["query"],
    },
  },
];
