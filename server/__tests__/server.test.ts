import { describe, it, afterEach } from "node:test";
import assert from "node:assert/strict";
import express, { type Request, type Response } from "express";
import {
  buildSystemInstruction,
  DEFAULT_JARVIS_INSTRUCTION,
  getActiveChatProvider,
  getActiveImageProvider,
  getActiveTtsProvider,
  LIMITS,
  resolveChatModel,
} from "../config.ts";
import {
  classifyGeminiError,
  ensureWavBuffer,
  extractGroundingSources,
  extractVideoUrl,
  normalizeHistory,
} from "../gemini.ts";
import {
  buildNvidiaMessages,
  buildNvidiaTools,
  classifyNvidiaHttpError,
  curateNvidiaModels,
  detectImageMimeFromBase64,
  extractNvidiaImageBase64,
  parseNvidiaSseDataLine,
  stripThinkTags,
} from "../nvidia.ts";
import {
  classifyOpenAiHttpError,
  mapAspectRatioToOpenAiSize,
} from "../openai.ts";
import { createRateLimiter, requireApiAccess, securityHeaders } from "../middleware.ts";
import { createGeminiRouter } from "../routes/gemini.ts";

function createMockRes() {
  const headers: Record<string, string> = {};
  let statusCode = 200;
  let body: unknown = undefined;

  const res = {
    setHeader(key: string, value: string) {
      headers[key.toLowerCase()] = value;
      return this;
    },
    status(code: number) {
      statusCode = code;
      return this;
    },
    json(payload: unknown) {
      body = payload;
      return this;
    },
  } as unknown as Response;

  return {
    res,
    getHeaders: () => headers,
    getStatus: () => statusCode,
    getBody: () => body,
  };
}

describe("server/config", () => {
  it("appends tool enforcement rule even when custom instruction is passed", () => {
    const result = buildSystemInstruction("Sé un analista conciso.", true);
    assert.ok(result.includes("Sé un analista conciso."));
    assert.ok(result.includes("REGLA CRÍTICA"));
  });

  it("omits tool enforcement rule when tools are disabled", () => {
    const result = buildSystemInstruction("", false);
    assert.equal(result, DEFAULT_JARVIS_INSTRUCTION);
    assert.ok(!result.includes("REGLA CRÍTICA"));
  });
});

describe("server/gemini utilities", () => {
  it("normalizes history: drops leading model turns, merges adjacent roles, drops trailing user turn", () => {
    const history = [
      { role: "jarvis", text: "Saludo inicial" },
      { role: "user", text: "Hola" },
      { role: "user", text: "¿Cómo estás?" },
      { role: "jarvis", text: "Muy bien, Señor." },
      { role: "user", text: "Turno sin respuesta" },
    ];

    const normalized = normalizeHistory(history);
    assert.deepEqual(normalized, [
      { role: "user", parts: [{ text: "Hola\n¿Cómo estás?" }] },
      { role: "model", parts: [{ text: "Muy bien, Señor." }] },
    ]);
  });

  it("caps history length to LIMITS.MAX_HISTORY_TURNS", () => {
    const longHistory = Array.from({ length: LIMITS.MAX_HISTORY_TURNS + 20 }, (_, i) => ({
      role: i % 2 === 0 ? "user" : "jarvis",
      text: `msg-${i}`,
    }));
    const normalized = normalizeHistory(longHistory);
    assert.ok(normalized.length <= LIMITS.MAX_HISTORY_TURNS);
  });

  it("wraps raw PCM bytes with a valid 44-byte RIFF/WAVE header", () => {
    const pcm = Buffer.from([1, 2, 3, 4]);
    const wav = ensureWavBuffer(pcm, 24000);
    assert.equal(wav.length, 48);
    assert.equal(wav.subarray(0, 4).toString("ascii"), "RIFF");
    assert.equal(wav.subarray(8, 12).toString("ascii"), "WAVE");
    assert.equal(wav.readUInt32LE(24), 24000);
    assert.equal(wav.readUInt32LE(40), 4);
  });

  it("does not double-wrap a buffer that already has a WAV header", () => {
    const existing = ensureWavBuffer(Buffer.from([9, 8, 7, 6]), 24000);
    assert.equal(ensureWavBuffer(existing, 24000), existing);
  });

  it("deduplicates web grounding sources", () => {
    const sources = extractGroundingSources({
      candidates: [
        {
          groundingMetadata: {
            groundingChunks: [
              { web: { uri: "https://a.com", title: "A" } },
              { web: { uri: "https://a.com", title: "A dup" } },
              { web: { uri: "https://b.com" } },
            ],
          },
        },
      ],
    });
    assert.deepEqual(sources, [
      { uri: "https://a.com", title: "A" },
      { uri: "https://b.com", title: "https://b.com" },
    ]);
  });

  it("extracts base64 or URI video output only when completed", () => {
    assert.equal(extractVideoUrl({ status: "in_progress" }), undefined);
    assert.equal(
      extractVideoUrl({
        status: "completed",
        output_video: { data: "AAAA", mime_type: "video/mp4" },
      }),
      "data:video/mp4;base64,AAAA"
    );
    assert.equal(
      extractVideoUrl({
        status: "completed",
        output_video: { uri: "https://cdn.example/v.mp4" },
      }),
      "https://cdn.example/v.mp4"
    );
  });

  it("classifies API key, quota, safety and network errors accurately", () => {
    assert.equal(
      classifyGeminiError({ status: 401, message: "API_KEY_INVALID" }).errorType,
      "API_KEY"
    );
    assert.equal(
      classifyGeminiError({ status: 429, message: "RESOURCE_EXHAUSTED" }).errorType,
      "QUOTA"
    );
    assert.equal(
      classifyGeminiError({ message: "Response blocked by safety" }).errorType,
      "SAFETY"
    );
    assert.equal(
      classifyGeminiError({ message: "fetch failed ECONNRESET" }).errorType,
      "NETWORK"
    );
  });
});

describe("server/middleware", () => {
  afterEach(() => {
    delete process.env.JARVIS_API_SECRET;
  });

  it("sets standard security headers", () => {
    const { res, getHeaders } = createMockRes();
    let called = 0;
    securityHeaders({} as Request, res, () => {
      called += 1;
    });
    assert.equal(called, 1);
    assert.equal(getHeaders()["x-content-type-options"], "nosniff");
    assert.equal(getHeaders()["x-frame-options"], "DENY");
  });

  it("enforces rate limits per IP and returns 429 with Retry-After", () => {
    const limiter = createRateLimiter({ windowMs: 60_000, max: 2 });
    const req = { ip: "10.0.0.1" } as Request;
    let called = 0;
    const next = () => {
      called += 1;
    };

    limiter(req, createMockRes().res, next);
    limiter(req, createMockRes().res, next);
    assert.equal(called, 2);

    const blocked = createMockRes();
    limiter(req, blocked.res, next);
    assert.equal(called, 2);
    assert.equal(blocked.getStatus(), 429);
    assert.ok(blocked.getHeaders()["retry-after"]);
  });

  it("enforces JARVIS_API_SECRET when configured and allows bypass when unset", () => {
    let called = 0;
    const next = () => {
      called += 1;
    };
    const mkReq = (key?: string) =>
      ({
        header: (name: string) =>
          name.toLowerCase() === "x-api-key" ? key : undefined,
      }) as unknown as Request;

    requireApiAccess(mkReq(), createMockRes().res, next);
    assert.equal(called, 1);

    process.env.JARVIS_API_SECRET = "super-secret";

    const denied = createMockRes();
    requireApiAccess(mkReq("wrong"), denied.res, next);
    assert.equal(denied.getStatus(), 401);
    assert.equal(called, 1);

    requireApiAccess(mkReq("super-secret"), createMockRes().res, next);
    assert.equal(called, 2);
  });
});

describe("server/routes/gemini SSE POST", () => {
  const originalGeminiKey = process.env.GEMINI_API_KEY;
  const originalNvidiaKey = process.env.NVIDIA_API_KEY;
  const originalOpenAiKey = process.env.OPENAI_API_KEY;
  const originalProvider = process.env.AI_PROVIDER;
  const originalTtsProvider = process.env.TTS_PROVIDER;

  afterEach(() => {
    if (originalGeminiKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = originalGeminiKey;
    if (originalNvidiaKey === undefined) delete process.env.NVIDIA_API_KEY;
    else process.env.NVIDIA_API_KEY = originalNvidiaKey;
    if (originalOpenAiKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = originalOpenAiKey;
    if (originalProvider === undefined) delete process.env.AI_PROVIDER;
    else process.env.AI_PROVIDER = originalProvider;
    if (originalTtsProvider === undefined) delete process.env.TTS_PROVIDER;
    else process.env.TTS_PROVIDER = originalTtsProvider;
  });

  it("emits an SSE error event (not an empty stream) on POST /chat/stream when API key is missing", async () => {
    delete process.env.GEMINI_API_KEY;
    delete process.env.NVIDIA_API_KEY;
    delete process.env.OPENAI_API_KEY;
    delete process.env.AI_PROVIDER;
    delete process.env.TTS_PROVIDER;
    const app = express();
    app.use("/api/gemini", createGeminiRouter());
    const server = await new Promise<import("node:http").Server>((resolve) => {
      const s = app.listen(0, "127.0.0.1", () => resolve(s));
    });

    try {
      const addr = server.address();
      assert.ok(addr && typeof addr === "object");
      const res = await fetch(`http://127.0.0.1:${addr.port}/api/gemini/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: "Hola" }),
      });

      assert.equal(res.status, 200);
      assert.ok(res.headers.get("content-type")?.includes("text/event-stream"));
      const body = await res.text();
      assert.ok(body.includes("event: error"), `Expected SSE error event, got: ${body}`);
      assert.ok(body.includes("API_KEY"));

      // TTS returns 204 when GEMINI_API_KEY is unset so browser speechSynthesis takes over cleanly
      const ttsRes = await fetch(`http://127.0.0.1:${addr.port}/api/gemini/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: "Hola Señor" }),
      });
      assert.equal(ttsRes.status, 204);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });
});

describe("server/nvidia provider & utilities", () => {
  const originalNvidiaKey = process.env.NVIDIA_API_KEY;
  const originalProvider = process.env.AI_PROVIDER;
  const originalNvidiaModel = process.env.NVIDIA_MODEL;

  afterEach(() => {
    if (originalNvidiaKey === undefined) delete process.env.NVIDIA_API_KEY;
    else process.env.NVIDIA_API_KEY = originalNvidiaKey;
    if (originalProvider === undefined) delete process.env.AI_PROVIDER;
    else process.env.AI_PROVIDER = originalProvider;
    if (originalNvidiaModel === undefined) delete process.env.NVIDIA_MODEL;
    else process.env.NVIDIA_MODEL = originalNvidiaModel;
  });

  it("auto-selects nvidia when NVIDIA_API_KEY is set and respects NVIDIA_MODEL override", () => {
    delete process.env.AI_PROVIDER;
    process.env.NVIDIA_API_KEY = "nvapi-test";
    process.env.NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b";

    assert.equal(getActiveChatProvider(), "nvidia");
    assert.equal(resolveChatModel("nvidia", undefined), "nvidia/nemotron-3-ultra-550b-a55b");
    assert.equal(
      resolveChatModel("nvidia", "nvidia/nemotron-3.5-lightning"),
      "nvidia/nemotron-3.5-lightning"
    );

    const curated = curateNvidiaModels([
      "nvidia/nv-embedqa-e5-v5",
      "nvidia/nemotron-3-ultra-550b-a55b",
      "nvidia/nemotron-3.5-lightning",
      "black-forest-labs/flux.1-dev",
    ]);
    assert.deepEqual(
      curated.map((m) => m.id),
      ["nvidia/nemotron-3.5-lightning", "nvidia/nemotron-3-ultra-550b-a55b"]
    );
  });

  it("converts history to OpenAI messages and filters Gemini-only media tools when Gemini is absent", () => {
    const msgs = buildNvidiaMessages(
      "System prompt",
      [
        { role: "user", parts: [{ text: "Hola" }] },
        { role: "model", parts: [{ text: "A sus órdenes, Señor." }] },
      ],
      "Abre el mapa"
    );
    assert.deepEqual(msgs, [
      { role: "system", content: "System prompt" },
      { role: "user", content: "Hola" },
      { role: "assistant", content: "A sus órdenes, Señor." },
      { role: "user", content: "Abre el mapa" },
    ]);

    const nvidiaWithImageTools = buildNvidiaTools(true, false).map((t) => t.function.name);
    assert.deepEqual(nvidiaWithImageTools, ["generate_image", "search_gmail", "open_map"]);

    const allTools = buildNvidiaTools(true, true).map((t) => t.function.name);
    assert.equal(allTools.length, 4);

    assert.equal(detectImageMimeFromBase64("/9j/4AAQ"), "image/jpeg");
    assert.equal(detectImageMimeFromBase64("iVBORw0K"), "image/png");
    assert.deepEqual(
      extractNvidiaImageBase64({ artifacts: [{ base64: "/9j/abc", finishReason: "SUCCESS" }] }),
      { base64: "/9j/abc" }
    );
    assert.deepEqual(
      extractNvidiaImageBase64({ artifacts: [{ finishReason: "CONTENT_FILTERED" }] }),
      { base64: null, filtered: true }
    );
  });

  it("parses NVIDIA SSE delta chunks, tool call deltas, [DONE] and strips <think> tags", () => {
    assert.deepEqual(parseNvidiaSseDataLine("data: [DONE]"), { done: true });

    const textChunk = parseNvidiaSseDataLine(
      'data: {"choices":[{"delta":{"content":"Hola Señor"}}]}'
    );
    assert.equal(textChunk?.textDelta, "Hola Señor");

    const toolChunk = parseNvidiaSseDataLine(
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"open_map","arguments":"{\\"query\\":\\"CDMX\\"}"}}]}}]}'
    );
    assert.equal(toolChunk?.toolCallDeltas?.[0]?.name, "open_map");

    assert.equal(stripThinkTags("<think>razonamiento</think>\nA sus órdenes, Señor."), "A sus órdenes, Señor.");
    assert.equal(classifyNvidiaHttpError(401, "Unauthorized", "meta/llama-3.3-70b-instruct").errorType, "API_KEY");
    assert.equal(classifyNvidiaHttpError(429, "Rate limit", "meta/llama-3.3-70b-instruct").errorType, "QUOTA");
  });
});

describe("server/openai provider & utilities", () => {
  const saved = {
    nvidia: process.env.NVIDIA_API_KEY,
    openai: process.env.OPENAI_API_KEY,
    gemini: process.env.GEMINI_API_KEY,
    ai: process.env.AI_PROVIDER,
    img: process.env.IMAGE_PROVIDER,
    tts: process.env.TTS_PROVIDER,
  };

  afterEach(() => {
    const restore = (key: string, val: string | undefined) => {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    };
    restore("NVIDIA_API_KEY", saved.nvidia);
    restore("OPENAI_API_KEY", saved.openai);
    restore("GEMINI_API_KEY", saved.gemini);
    restore("AI_PROVIDER", saved.ai);
    restore("IMAGE_PROVIDER", saved.img);
    restore("TTS_PROVIDER", saved.tts);
  });

  it("supports hybrid mode: NVIDIA for chat + OpenAI for images & TTS when Gemini is unset", () => {
    delete process.env.GEMINI_API_KEY;
    delete process.env.AI_PROVIDER;
    delete process.env.IMAGE_PROVIDER;
    delete process.env.TTS_PROVIDER;
    process.env.NVIDIA_API_KEY = "nvapi-test";
    process.env.OPENAI_API_KEY = "sk-test";

    assert.equal(getActiveChatProvider(), "nvidia");
    assert.equal(getActiveImageProvider(), "openai");
    assert.equal(getActiveTtsProvider(), "openai");

    delete process.env.NVIDIA_API_KEY;
    assert.equal(getActiveChatProvider(), "openai");
    assert.equal(resolveChatModel("openai", undefined), "gpt-4.1-mini");
  });

  it("maps aspect ratios for gpt-image-1 and dall-e-3 and classifies OpenAI errors", () => {
    assert.equal(mapAspectRatioToOpenAiSize("16:9", "gpt-image-1"), "1536x1024");
    assert.equal(mapAspectRatioToOpenAiSize("16:9", "dall-e-3"), "1792x1024");
    assert.equal(mapAspectRatioToOpenAiSize("9:16", "gpt-image-1"), "1024x1536");
    assert.equal(mapAspectRatioToOpenAiSize("1:1", "gpt-image-1"), "1024x1024");

    assert.equal(classifyOpenAiHttpError(401, "invalid_api_key", "gpt-image-1").errorType, "API_KEY");
    assert.equal(classifyOpenAiHttpError(429, "insufficient_quota", "gpt-image-1").errorType, "QUOTA");
    assert.equal(classifyOpenAiHttpError(400, "content_policy_violation", "gpt-image-1").errorType, "SAFETY");
  });
});
