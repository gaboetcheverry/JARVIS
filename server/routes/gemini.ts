import express, { type Request, type Response } from "express";
import { Modality, type Content, type FunctionCall } from "@google/genai";
import {
  JARVIS_TOOLS,
  LIMITS,
  buildSystemInstruction,
  getActiveChatProvider,
  getActiveImageProvider,
  getActiveTtsProvider,
  resolveChatModel,
  type ChatProvider,
} from "../config.ts";
import {
  classifyGeminiError,
  ensureWavBuffer,
  extractGroundingSources,
  extractVideoUrl,
  generateImageInternal,
  getAiClient,
  normalizeHistory,
  withRetry,
  type ClassifiedError,
} from "../gemini.ts";
import {
  NvidiaApiError,
  generateNvidiaImage,
  getLiveNvidiaModels,
  sendNvidiaChat,
  streamNvidiaChat,
} from "../nvidia.ts";
import {
  OpenAiApiError,
  generateOpenAiTTS,
  generateOrEditOpenAiImage,
  sendOpenAiChat,
  streamOpenAiChat,
} from "../openai.ts";
import { createRateLimiter } from "../middleware.ts";

const INTERACTION_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;

interface PreparedChatContext {
  provider: ChatProvider;
  trimmedMessage: string;
  effectiveModel: string;
  enableSearch: boolean;
  allowTools: boolean;
  formattedHistory: Content[];
  tools: Array<Record<string, unknown>>;
  systemInstruction: string;
}

async function prepareChatContext(body: unknown): Promise<
  | { ok: true; ctx: PreparedChatContext }
  | { ok: false; status: number; error: { errorType: string; message: string } }
> {
  const { message, history, model, systemInstruction, useSearch, disableTools } =
    (body || {}) as {
      message?: unknown;
      history?: unknown;
      model?: unknown;
      systemInstruction?: unknown;
      useSearch?: unknown;
      disableTools?: unknown;
    };

  if (typeof message !== "string" || !message.trim()) {
    return {
      ok: false,
      status: 400,
      error: {
        errorType: "UNKNOWN",
        message: "Señor, no he recibido ningún mensaje para procesar.",
      },
    };
  }

  if (message.length > LIMITS.MAX_MESSAGE_LENGTH) {
    return {
      ok: false,
      status: 400,
      error: {
        errorType: "UNKNOWN",
        message: `Señor, el mensaje excede el límite de ${LIMITS.MAX_MESSAGE_LENGTH} caracteres.`,
      },
    };
  }

  const provider = getActiveChatProvider();
  const liveNvidiaModels =
    provider === "nvidia" ? await getLiveNvidiaModels() : undefined;
  const enableSearch = provider === "gemini" && Boolean(useSearch);
  const allowTools = !Boolean(disableTools);
  const selectedModel = resolveChatModel(provider, model, liveNvidiaModels);
  const effectiveModel =
    provider === "gemini" && enableSearch ? "gemini-4-hydrogen" : selectedModel;

  const tools: Array<Record<string, unknown>> = [];
  if (enableSearch) {
    tools.push({ googleSearch: {} });
  }
  if (allowTools) {
    tools.push({ functionDeclarations: JARVIS_TOOLS });
  }

  return {
    ok: true,
    ctx: {
      provider,
      trimmedMessage: message.trim(),
      effectiveModel,
      enableSearch,
      allowTools,
      formattedHistory: normalizeHistory(history),
      tools,
      systemInstruction: buildSystemInstruction(systemInstruction, allowTools),
    },
  };
}

function classifyProviderError(error: unknown, modelName: string): ClassifiedError {
  if (error instanceof NvidiaApiError || error instanceof OpenAiApiError) {
    return {
      status: error.status,
      errorType: error.errorType,
      message: error.message,
    };
  }
  return classifyGeminiError(error, modelName);
}

type ToolExecutionResult =
  | { ok: true; payload: Record<string, unknown> }
  | { ok: false; error: ClassifiedError };

async function executeToolCall(
  call: FunctionCall,
  fallbackMessage: string,
  effectiveModel: string
): Promise<ToolExecutionResult | null> {
  const args = (call.args || {}) as Record<string, unknown>;

  if (call.name === "generate_image") {
    const imgPrompt =
      typeof args.prompt === "string" && args.prompt.trim()
        ? args.prompt.trim()
        : fallbackMessage;
    const aspectRatio =
      typeof args.aspectRatio === "string" ? args.aspectRatio : "1:1";

    const imageProvider = getActiveImageProvider();

    try {
      if (imageProvider === "openai") {
        const openAiImg = await generateOrEditOpenAiImage({
          prompt: imgPrompt,
          aspectRatio,
        });
        return {
          ok: true,
          payload: {
            text: "Imagen generada con OpenAI, Señor. Puede verla aquí abajo y en Estudio Imagen.",
            imageUrl: openAiImg.imageUrl,
            sources: [],
            modelUsed: openAiImg.modelUsed,
          },
        };
      }

      if (imageProvider === "nvidia") {
        const nvidiaImg = await generateNvidiaImage({
          prompt: imgPrompt,
          aspectRatio,
        });
        return {
          ok: true,
          payload: {
            text: "Imagen generada con NVIDIA FLUX, Señor. Puede verla aquí abajo y en Estudio Imagen.",
            imageUrl: nvidiaImg.imageUrl,
            sources: [],
            modelUsed: nvidiaImg.modelUsed,
          },
        };
      }

      const imgResult = await generateImageInternal({
        prompt: imgPrompt,
        aspectRatio,
      });

      if (!imgResult.imageUrl) {
        return {
          ok: false,
          error: {
            status: 502,
            errorType: "UNKNOWN",
            message:
              imgResult.text ||
              "Señor, no pude completar la generación de esa imagen. Intente describirla de otra forma.",
          },
        };
      }

      return {
        ok: true,
        payload: {
          text: "Imagen generada, Señor. Puede verla aquí abajo y en Estudio Imagen.",
          imageUrl: imgResult.imageUrl,
          sources: imgResult.sources,
          modelUsed: "gemini-nano-banana-2.1",
        },
      };
    } catch (imgErr) {
      return {
        ok: false,
        error: classifyProviderError(imgErr, imageProvider),
      };
    }
  }

  if (call.name === "generate_video") {
    const vidPrompt =
      typeof args.prompt === "string" && args.prompt.trim()
        ? args.prompt.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH)
        : fallbackMessage.slice(0, LIMITS.MAX_PROMPT_LENGTH);
    const aspectRatio = args.aspectRatio === "9:16" ? "9:16" : "16:9";

    try {
      const vidAi = getAiClient();
      const interaction = await vidAi.interactions.create(
        {
          model: "gemini-omni-1.2-flash",
          input: vidPrompt,
          background: true,
          store: true,
          response_format: {
            type: "video",
            aspect_ratio: aspectRatio,
            duration: "5s",
            resolution: "720p",
          },
        },
        { timeout: 60_000 }
      );

      const videoUrl = extractVideoUrl(interaction);
      return {
        ok: true,
        payload: {
          text: videoUrl
            ? "Señor, su video ya está listo."
            : "Señor, he iniciado la síntesis de su video. Aparecerá aquí en unos momentos.",
          videoInteractionId: interaction.id,
          videoUrl,
          sources: [],
          modelUsed: "gemini-omni-1.2-flash",
        },
      };
    } catch (vidErr) {
      return {
        ok: false,
        error: classifyGeminiError(vidErr, "gemini-omni-1.2-flash"),
      };
    }
  }

  if (call.name === "search_gmail") {
    const gmailQuery = typeof args.query === "string" ? args.query.trim() : "";
    return {
      ok: true,
      payload: {
        text: gmailQuery
          ? `Consultando su bandeja de Gmail para "${gmailQuery}", Señor...`
          : "Consultando sus correos recientes en Gmail, Señor...",
        clientAction: { type: "gmail_search", query: gmailQuery },
        sources: [],
        modelUsed: effectiveModel,
      },
    };
  }

  if (call.name === "open_map") {
    const mapQuery = typeof args.query === "string" ? args.query.trim() : "";
    return {
      ok: true,
      payload: {
        text: mapQuery
          ? `Abriendo el Mapa Táctico para ubicar "${mapQuery}", Señor.`
          : "Abriendo el Mapa Táctico, Señor.",
        clientAction: { type: "open_map", query: mapQuery },
        sources: [],
        modelUsed: effectiveModel,
      },
    };
  }

  return null;
}

function createGeminiChatSession(ctx: PreparedChatContext) {
  const ai = getAiClient(ctx.enableSearch ? "v1beta" : undefined);
  return ai.chats.create({
    model: ctx.effectiveModel,
    config: {
      systemInstruction: ctx.systemInstruction,
      ...(ctx.tools.length > 0 ? { tools: ctx.tools } : {}),
      ...(ctx.enableSearch && ctx.allowTools
        ? { toolConfig: { includeServerSideToolInvocations: true } }
        : {}),
    },
    history: ctx.formattedHistory,
  });
}

export function createGeminiRouter() {
  const router = express.Router();

  const smallJson = express.json({ limit: "256kb" });
  const mediaJson = express.json({ limit: "25mb" });

  const chatLimiter = createRateLimiter({ windowMs: 60_000, max: 30 });
  const mediaLimiter = createRateLimiter({
    windowMs: 60_000,
    max: 10,
    message: "Señor, ha alcanzado el límite de generación multimedia por minuto.",
  });
  const pollLimiter = createRateLimiter({ windowMs: 60_000, max: 60 });

  // Multi-turn chat (JSON response — supports NVIDIA NIM & Gemini)
  router.post("/chat", chatLimiter, smallJson, async (req: Request, res: Response) => {
    const prepared = await prepareChatContext(req.body);
    if (!prepared.ok) {
      res.status(prepared.status).json(prepared.error);
      return;
    }

    const { ctx } = prepared;
    try {
      let text = "";
      let functionCalls: FunctionCall[] | undefined;
      let sources: Array<{ title: string; uri: string }> = [];

      const hasImageBackend = Boolean(
        process.env.GEMINI_API_KEY?.trim() ||
          process.env.OPENAI_API_KEY?.trim() ||
          process.env.NVIDIA_API_KEY?.trim()
      );
      const hasVideoBackend = Boolean(process.env.GEMINI_API_KEY?.trim());

      if (ctx.provider === "nvidia") {
        const result = await sendNvidiaChat({
          model: ctx.effectiveModel,
          systemInstruction: ctx.systemInstruction,
          history: ctx.formattedHistory,
          message: ctx.trimmedMessage,
          allowTools: ctx.allowTools,
          includeImageTool: hasImageBackend,
          includeVideoTool: hasVideoBackend,
        });
        text = result.text;
        functionCalls = result.functionCalls;
      } else if (ctx.provider === "openai") {
        const result = await sendOpenAiChat({
          model: ctx.effectiveModel,
          systemInstruction: ctx.systemInstruction,
          history: ctx.formattedHistory,
          message: ctx.trimmedMessage,
          allowTools: ctx.allowTools,
          includeImageTool: hasImageBackend,
          includeVideoTool: hasVideoBackend,
        });
        text = result.text;
        functionCalls = result.functionCalls;
      } else {
        const response = await withRetry(async () => {
          const chat = createGeminiChatSession(ctx);
          return chat.sendMessage({ message: ctx.trimmedMessage });
        });
        text = response.text || "";
        functionCalls = response.functionCalls;
        sources = ctx.enableSearch ? extractGroundingSources(response) : [];
      }

      if (functionCalls && functionCalls.length > 0) {
        const toolResult = await executeToolCall(
          functionCalls[0],
          ctx.trimmedMessage,
          ctx.effectiveModel
        );
        if (toolResult) {
          if (!toolResult.ok) {
            res.status(toolResult.error.status).json({
              errorType: toolResult.error.errorType,
              message: toolResult.error.message,
            });
            return;
          }
          res.json(toolResult.payload);
          return;
        }
      }

      res.json({ text, sources, modelUsed: ctx.effectiveModel });
    } catch (error) {
      console.error("Chat API Error:", error);
      const classified = classifyProviderError(error, ctx.effectiveModel);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Multi-turn chat with Server-Sent Events (SSE) streaming (NVIDIA NIM & Gemini)
  router.post("/chat/stream", chatLimiter, smallJson, async (req: Request, res: Response) => {
    const prepared = await prepareChatContext(req.body);
    if (!prepared.ok) {
      res.status(prepared.status).json(prepared.error);
      return;
    }

    const { ctx } = prepared;
    let clientClosed = false;
    const abortController = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) {
        clientClosed = true;
        abortController.abort();
      }
    });

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("X-Accel-Buffering", "no");
    res.flushHeaders?.();

    const sendEvent = (event: string, data: unknown) => {
      if (clientClosed || res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      let fullText = "";
      let firstFunctionCall: FunctionCall | undefined;
      let sources: Array<{ title: string; uri: string }> = [];

      const hasImageBackend = Boolean(
        process.env.GEMINI_API_KEY?.trim() ||
          process.env.OPENAI_API_KEY?.trim() ||
          process.env.NVIDIA_API_KEY?.trim()
      );
      const hasVideoBackend = Boolean(process.env.GEMINI_API_KEY?.trim());

      if (ctx.provider === "nvidia") {
        const result = await streamNvidiaChat(
          {
            model: ctx.effectiveModel,
            systemInstruction: ctx.systemInstruction,
            history: ctx.formattedHistory,
            message: ctx.trimmedMessage,
            allowTools: ctx.allowTools,
            includeImageTool: hasImageBackend,
            includeVideoTool: hasVideoBackend,
            signal: abortController.signal,
          },
          (piece) => {
            sendEvent("delta", { text: piece });
          }
        );
        fullText = result.text;
        firstFunctionCall = result.functionCalls[0];
      } else if (ctx.provider === "openai") {
        const result = await streamOpenAiChat(
          {
            model: ctx.effectiveModel,
            systemInstruction: ctx.systemInstruction,
            history: ctx.formattedHistory,
            message: ctx.trimmedMessage,
            allowTools: ctx.allowTools,
            includeImageTool: hasImageBackend,
            includeVideoTool: hasVideoBackend,
            signal: abortController.signal,
          },
          (piece) => {
            sendEvent("delta", { text: piece });
          }
        );
        fullText = result.text;
        firstFunctionCall = result.functionCalls[0];
      } else {
        const chat = createGeminiChatSession(ctx);
        const stream = await chat.sendMessageStream({ message: ctx.trimmedMessage });
        let groundingResponse: Parameters<typeof extractGroundingSources>[0] | null = null;

        for await (const chunk of stream) {
          if (clientClosed) break;

          if (!firstFunctionCall && chunk.functionCalls && chunk.functionCalls.length > 0) {
            firstFunctionCall = chunk.functionCalls[0];
          }

          if (chunk.candidates?.[0]?.groundingMetadata?.groundingChunks?.length) {
            groundingResponse = chunk;
          }

          if (!firstFunctionCall) {
            const piece = chunk.text;
            if (piece) {
              fullText += piece;
              sendEvent("delta", { text: piece });
            }
          }
        }

        if (ctx.enableSearch && groundingResponse) {
          sources = extractGroundingSources(groundingResponse);
        }
      }

      if (clientClosed) {
        if (!res.writableEnded) res.end();
        return;
      }

      if (firstFunctionCall) {
        const toolResult = await executeToolCall(
          firstFunctionCall,
          ctx.trimmedMessage,
          ctx.effectiveModel
        );
        if (toolResult) {
          if (!toolResult.ok) {
            sendEvent("error", {
              errorType: toolResult.error.errorType,
              message: toolResult.error.message,
            });
          } else {
            sendEvent("done", toolResult.payload);
          }
          res.end();
          return;
        }
      }

      sendEvent("done", {
        text: fullText,
        sources,
        modelUsed: ctx.effectiveModel,
      });
      res.end();
    } catch (error) {
      if (clientClosed) {
        if (!res.writableEnded) res.end();
        return;
      }
      console.error("Chat Stream API Error:", error);
      const classified = classifyProviderError(error, ctx.effectiveModel);
      sendEvent("error", {
        errorType: classified.errorType,
        message: classified.message,
      });
      if (!res.writableEnded) res.end();
    }
  });

  // Text-to-Speech (Gemini TTS -> OpenAI TTS -> 204 browser speechSynthesis fallback)
  router.post("/tts", chatLimiter, smallJson, async (req: Request, res: Response) => {
    const ttsProvider = getActiveTtsProvider();
    try {
      const { text } = req.body as { text?: unknown };
      if (typeof text !== "string" || !text.trim()) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: "Texto vacío para síntesis de voz.",
        });
        return;
      }

      if (ttsProvider === "browser") {
        res.status(204).end();
        return;
      }

      if (ttsProvider === "openai") {
        const wavBuffer = await generateOpenAiTTS(text);
        res.setHeader("Content-Type", "audio/wav");
        res.setHeader("Cache-Control", "no-store");
        res.send(wavBuffer);
        return;
      }

      const safeText = text.trim().slice(0, LIMITS.MAX_TTS_LENGTH);
      const ai = getAiClient("v1beta");
      const response = await withRetry(async () => {
        return ai.models.generateContent({
          model: "gemini-3.8-flash-lite-tts",
          contents: [
            {
              role: "user",
              parts: [
                {
                  text: safeText,
                  speechMetadata: {
                    style: "Calm, sophisticated, concise AI assistant speaking Spanish",
                  },
                },
              ],
            },
          ],
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: "Zephyr" },
              },
            },
          },
        });
      });

      const base64Audio =
        response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

      if (!base64Audio) {
        res.status(502).json({
          errorType: "UNKNOWN",
          message: "No se pudo generar el audio de voz.",
        });
        return;
      }

      const rawBuffer = Buffer.from(base64Audio, "base64");
      const wavBuffer = ensureWavBuffer(rawBuffer, 24000);

      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "no-store");
      res.send(wavBuffer);
    } catch (error) {
      console.error("TTS API Error:", error);
      const classified = classifyProviderError(error, ttsProvider);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Create & Edit Images (supports Gemini, OpenAI gpt-image-1/dall-e-3, and NVIDIA FLUX)
  router.post("/image", mediaLimiter, mediaJson, async (req: Request, res: Response) => {
    const imageProvider = getActiveImageProvider();
    let modelName: string = imageProvider;

    try {
      const { prompt, imageBase64, imageMimeType, aspectRatio, imageSize, useSearch } =
        req.body as {
          prompt?: unknown;
          imageBase64?: unknown;
          imageMimeType?: unknown;
          aspectRatio?: unknown;
          imageSize?: unknown;
          useSearch?: unknown;
        };

      if (typeof prompt !== "string" || !prompt.trim()) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message:
            "Señor, debe proporcionar una descripción para crear o editar la imagen.",
        });
        return;
      }

      const isEditing = typeof imageBase64 === "string" && imageBase64.trim().length > 0;

      if (imageProvider === "openai") {
        modelName = process.env.OPENAI_IMAGE_MODEL?.trim() || "gpt-image-1";
        const result = await generateOrEditOpenAiImage({
          prompt,
          imageBase64: typeof imageBase64 === "string" ? imageBase64 : undefined,
          imageMimeType: typeof imageMimeType === "string" ? imageMimeType : undefined,
          aspectRatio: typeof aspectRatio === "string" ? aspectRatio : undefined,
        });
        res.json(result);
        return;
      }

      if (imageProvider === "nvidia") {
        if (isEditing) {
          res.status(400).json({
            errorType: "API_KEY",
            message:
              "Señor, la edición de imágenes subidas requiere OPENAI_API_KEY o GEMINI_API_KEY en su archivo .env.",
          });
          return;
        }
        modelName = process.env.NVIDIA_IMAGE_MODEL?.trim() || "black-forest-labs/flux.1-schnell";
        const result = await generateNvidiaImage({
          prompt,
          aspectRatio: typeof aspectRatio === "string" ? aspectRatio : undefined,
        });
        res.json(result);
        return;
      }

      modelName = "gemini-nano-banana-2.1";
      const result = await generateImageInternal({
        prompt,
        imageBase64: typeof imageBase64 === "string" ? imageBase64 : undefined,
        imageMimeType: typeof imageMimeType === "string" ? imageMimeType : undefined,
        aspectRatio: typeof aspectRatio === "string" ? aspectRatio : undefined,
        imageSize: typeof imageSize === "string" ? imageSize : undefined,
        useSearch: Boolean(useSearch),
      });

      if (!result.imageUrl) {
        res.status(502).json({
          errorType: "UNKNOWN",
          message:
            result.text ||
            "No se generó ninguna imagen en la respuesta, Señor. Intente ajustar la descripción.",
        });
        return;
      }

      res.json(result);
    } catch (error) {
      console.error("Image API Error:", error);
      const classified = classifyProviderError(error, modelName);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Text-to-Video & Image-to-Video (requires GEMINI_API_KEY)
  router.post("/video", mediaLimiter, mediaJson, async (req: Request, res: Response) => {
    const modelName = "gemini-omni-1.2-flash";
    try {
      const { prompt, imageBase64, imageMimeType, aspectRatio, duration, resolution } =
        req.body as {
          prompt?: unknown;
          imageBase64?: unknown;
          imageMimeType?: unknown;
          aspectRatio?: unknown;
          duration?: unknown;
          resolution?: unknown;
        };

      if (typeof prompt !== "string" || !prompt.trim()) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: "Señor, debe proporcionar una descripción para generar el video.",
        });
        return;
      }

      const safeAspectRatio = aspectRatio === "9:16" ? "9:16" : "16:9";
      const validDurations = new Set(["5s", "8s", "10s"]);
      const safeDuration =
        typeof duration === "string" && validDurations.has(duration) ? duration : "5s";
      const safeResolution = resolution === "1080p" ? "1080p" : "720p";
      const safePrompt = prompt.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH);

      const hasImage = typeof imageBase64 === "string" && imageBase64.trim().length > 0;
      const input = hasImage
        ? [
            {
              type: "image" as const,
              mime_type:
                typeof imageMimeType === "string" && imageMimeType.trim()
                  ? imageMimeType.trim()
                  : "image/png",
              data: imageBase64.trim(),
            },
            { type: "text" as const, text: safePrompt },
          ]
        : safePrompt;

      const ai = getAiClient();
      const interaction = await ai.interactions.create(
        {
          model: modelName,
          input,
          background: true,
          store: true,
          response_format: {
            type: "video",
            aspect_ratio: safeAspectRatio,
            duration: safeDuration,
            resolution: safeResolution,
          },
        },
        { timeout: 60_000 }
      );

      const videoUrl = extractVideoUrl(interaction);
      if (videoUrl) {
        res.json({
          interactionId: interaction.id,
          status: "completed",
          videoUrl,
        });
        return;
      }

      res.json({
        interactionId: interaction.id,
        status: interaction.status || "in_progress",
      });
    } catch (error) {
      console.error("Gemini Video API Error:", error);
      const classified = classifyGeminiError(error, modelName);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Poll video generation interaction status
  router.get("/video/:id", pollLimiter, async (req: Request, res: Response) => {
    const modelName = "gemini-omni-1.2-flash";
    try {
      const interactionId = req.params.id;
      if (!interactionId || !INTERACTION_ID_RE.test(interactionId)) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: "ID de interacción inválido o requerido.",
        });
        return;
      }

      const ai = getAiClient();
      const interaction = await ai.interactions.get(interactionId);

      if (interaction.status === "completed") {
        const videoUrl = extractVideoUrl(interaction);
        if (videoUrl) {
          res.json({
            interactionId: interaction.id,
            status: "completed",
            videoUrl,
          });
          return;
        }
        res.status(502).json({
          errorType: "UNKNOWN",
          status: "failed",
          message: "La generación finalizó pero no devolvió un archivo de video.",
        });
        return;
      }

      if (interaction.status === "failed" || interaction.status === "cancelled") {
        res.status(500).json({
          errorType: "UNKNOWN",
          status: interaction.status,
          message: "Señor, la generación de video falló o fue cancelada.",
        });
        return;
      }

      res.json({
        interactionId: interaction.id,
        status: interaction.status,
      });
    } catch (error) {
      console.error("Gemini Video Poll Error:", error);
      const classified = classifyGeminiError(error, modelName);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  return router;
}
