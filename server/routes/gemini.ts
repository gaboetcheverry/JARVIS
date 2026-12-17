import express, { type Request, type Response } from "express";
import { Modality } from "@google/genai";
import {
  ALLOWED_CHAT_MODELS,
  JARVIS_TOOLS,
  LIMITS,
  buildSystemInstruction,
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
} from "../gemini.ts";
import { createRateLimiter } from "../middleware.ts";

const INTERACTION_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;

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

  // Multi-turn Gemini chat with model selector, tools & optional Google Search Grounding
  router.post("/chat", chatLimiter, smallJson, async (req: Request, res: Response) => {
    let selectedModel = "gemini-4-hydrogen";
    try {
      const { message, history, model, systemInstruction, useSearch, disableTools } =
        req.body as {
          message?: unknown;
          history?: unknown;
          model?: unknown;
          systemInstruction?: unknown;
          useSearch?: unknown;
          disableTools?: unknown;
        };

      if (typeof message !== "string" || !message.trim()) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: "Señor, no he recibido ningún mensaje para procesar.",
        });
        return;
      }

      if (message.length > LIMITS.MAX_MESSAGE_LENGTH) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: `Señor, el mensaje excede el límite de ${LIMITS.MAX_MESSAGE_LENGTH} caracteres.`,
        });
        return;
      }

      if (typeof model === "string" && ALLOWED_CHAT_MODELS.has(model)) {
        selectedModel = model;
      }

      const enableSearch = Boolean(useSearch);
      const allowTools = !Boolean(disableTools);
      const effectiveModel = enableSearch ? "gemini-4-hydrogen" : selectedModel;
      selectedModel = effectiveModel;

      const effectiveInstruction = buildSystemInstruction(systemInstruction, allowTools);
      const ai = getAiClient(enableSearch ? "v1beta" : undefined);
      const formattedHistory = normalizeHistory(history);

      const tools: Array<Record<string, unknown>> = [];
      if (enableSearch) {
        tools.push({ googleSearch: {} });
      }
      if (allowTools) {
        tools.push({ functionDeclarations: JARVIS_TOOLS });
      }

      const response = await withRetry(async () => {
        const chat = ai.chats.create({
          model: effectiveModel,
          config: {
            systemInstruction: effectiveInstruction,
            ...(tools.length > 0 ? { tools } : {}),
            ...(enableSearch && allowTools
              ? { toolConfig: { includeServerSideToolInvocations: true } }
              : {}),
          },
          history: formattedHistory,
        });

        return chat.sendMessage({ message: message.trim() });
      });

      const functionCalls = response.functionCalls;
      if (functionCalls && functionCalls.length > 0) {
        const call = functionCalls[0];
        const args = (call.args || {}) as Record<string, unknown>;

        if (call.name === "generate_image") {
          const imgPrompt =
            typeof args.prompt === "string" && args.prompt.trim()
              ? args.prompt.trim()
              : message.trim();
          const aspectRatio =
            typeof args.aspectRatio === "string" ? args.aspectRatio : "1:1";

          try {
            selectedModel = "gemini-nano-banana-2.1";
            const imgResult = await generateImageInternal({
              prompt: imgPrompt,
              aspectRatio,
            });

            if (!imgResult.imageUrl) {
              res.status(502).json({
                errorType: "UNKNOWN",
                message:
                  imgResult.text ||
                  "Señor, no pude completar la generación de esa imagen. Intente describirla de otra forma.",
              });
              return;
            }

            res.json({
              text: "Imagen generada, Señor. Puede verla aquí abajo y en Estudio Imagen.",
              imageUrl: imgResult.imageUrl,
              sources: imgResult.sources,
              modelUsed: "gemini-nano-banana-2.1",
            });
            return;
          } catch (imgErr) {
            const classified = classifyGeminiError(imgErr, "gemini-nano-banana-2.1");
            res.status(classified.status).json({
              errorType: classified.errorType,
              message: classified.message,
            });
            return;
          }
        }

        if (call.name === "generate_video") {
          const vidPrompt =
            typeof args.prompt === "string" && args.prompt.trim()
              ? args.prompt.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH)
              : message.trim().slice(0, LIMITS.MAX_PROMPT_LENGTH);
          const aspectRatio = args.aspectRatio === "9:16" ? "9:16" : "16:9";

          try {
            selectedModel = "gemini-omni-1.2-flash";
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
            res.json({
              text: videoUrl
                ? "Señor, su video ya está listo."
                : "Señor, he iniciado la síntesis de su video. Aparecerá aquí en unos momentos.",
              videoInteractionId: interaction.id,
              videoUrl,
              sources: [],
              modelUsed: "gemini-omni-1.2-flash",
            });
            return;
          } catch (vidErr) {
            const classified = classifyGeminiError(vidErr, "gemini-omni-1.2-flash");
            res.status(classified.status).json({
              errorType: classified.errorType,
              message: classified.message,
            });
            return;
          }
        }

        if (call.name === "search_gmail") {
          const gmailQuery =
            typeof args.query === "string" ? args.query.trim() : "";
          res.json({
            text: gmailQuery
              ? `Consultando su bandeja de Gmail para "${gmailQuery}", Señor...`
              : "Consultando sus correos recientes en Gmail, Señor...",
            clientAction: { type: "gmail_search", query: gmailQuery },
            sources: [],
            modelUsed: effectiveModel,
          });
          return;
        }

        if (call.name === "open_map") {
          const mapQuery =
            typeof args.query === "string" ? args.query.trim() : "";
          res.json({
            text: mapQuery
              ? `Abriendo el Mapa Táctico para ubicar "${mapQuery}", Señor.`
              : "Abriendo el Mapa Táctico, Señor.",
            clientAction: { type: "open_map", query: mapQuery },
            sources: [],
            modelUsed: effectiveModel,
          });
          return;
        }
      }

      const text = response.text || "";
      const sources = enableSearch ? extractGroundingSources(response) : [];
      res.json({ text, sources, modelUsed: effectiveModel });
    } catch (error) {
      console.error("Gemini Chat API Error:", error);
      const classified = classifyGeminiError(error, selectedModel);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Gemini Text-to-Speech
  router.post("/tts", chatLimiter, smallJson, async (req: Request, res: Response) => {
    try {
      const { text } = req.body as { text?: unknown };
      if (typeof text !== "string" || !text.trim()) {
        res.status(400).json({
          errorType: "UNKNOWN",
          message: "Texto vacío para síntesis de voz.",
        });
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
      console.error("Gemini TTS API Error:", error);
      const classified = classifyGeminiError(error, "gemini-3.8-flash-lite-tts");
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Create & Edit Images
  router.post("/image", mediaLimiter, mediaJson, async (req: Request, res: Response) => {
    const modelName = "gemini-nano-banana-2.1";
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
      console.error("Gemini Image API Error:", error);
      const classified = classifyGeminiError(error, modelName);
      res.status(classified.status).json({
        errorType: classified.errorType,
        message: classified.message,
      });
    }
  });

  // Text-to-Video & Image-to-Video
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
