import "dotenv/config";
import express, { type Request, type Response } from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  getActiveChatProvider,
  getActiveImageProvider,
  getActiveTtsProvider,
  getAvailableModelsForProvider,
  resolveChatModel,
} from "./server/config.ts";
import { getLiveNvidiaModels } from "./server/nvidia.ts";
import { requireApiAccess, securityHeaders } from "./server/middleware.ts";
import { createGeminiRouter } from "./server/routes/gemini.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT) || 3000;
  const isProd =
    process.env.NODE_ENV === "production" || process.argv.includes("--prod");

  app.disable("x-powered-by");
  app.set("trust proxy", 1);
  app.use(securityHeaders);

  app.get("/api/health", (_req: Request, res: Response) => {
    const chatProvider = getActiveChatProvider();
    res.json({
      status: "ok",
      timestamp: new Date().toISOString(),
      uptimeSeconds: Math.round(process.uptime()),
      chatProvider,
      imageProvider: getActiveImageProvider(),
      ttsProvider: getActiveTtsProvider(),
      nvidiaConfigured: Boolean(process.env.NVIDIA_API_KEY?.trim()),
      openaiConfigured: Boolean(process.env.OPENAI_API_KEY?.trim()),
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
    });
  });

  // Public client configuration (provider, live models & Maps JS API key)
  app.get("/api/config", async (_req: Request, res: Response) => {
    const chatProvider = getActiveChatProvider();
    const mapsApiKey =
      process.env.VITE_GOOGLE_MAPS_API_KEY ||
      process.env.GOOGLE_MAPS_API_KEY ||
      "";
    const availableModels =
      chatProvider === "nvidia"
        ? await getLiveNvidiaModels()
        : getAvailableModelsForProvider(chatProvider);

    res.json({
      mapsApiKey,
      chatProvider,
      imageProvider: getActiveImageProvider(),
      ttsProvider: getActiveTtsProvider(),
      defaultModel: resolveChatModel(chatProvider, undefined, availableModels),
      availableModels,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      openaiConfigured: Boolean(process.env.OPENAI_API_KEY?.trim()),
      nvidiaConfigured: Boolean(process.env.NVIDIA_API_KEY?.trim()),
    });
  });

  app.use("/api/gemini", requireApiAccess, createGeminiRouter());

  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    const provider = getActiveChatProvider().toUpperCase();
    console.log(
      `J.A.R.V.Y.S. server (${isProd ? "production" : "development"} · ${provider}) listening on http://localhost:${PORT}`
    );
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
