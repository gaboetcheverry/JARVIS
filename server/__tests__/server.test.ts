import { describe, it, afterEach } from "node:test";
import assert from "node:assert/strict";
import express, { type Request, type Response } from "express";
import { buildSystemInstruction, DEFAULT_JARVIS_INSTRUCTION, LIMITS } from "../config.ts";
import {
  classifyGeminiError,
  ensureWavBuffer,
  extractGroundingSources,
  extractVideoUrl,
  normalizeHistory,
} from "../gemini.ts";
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
  const originalApiKey = process.env.GEMINI_API_KEY;

  afterEach(() => {
    if (originalApiKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = originalApiKey;
    }
  });

  it("emits an SSE error event (not an empty stream) on POST /chat/stream when API key is missing", async () => {
    delete process.env.GEMINI_API_KEY;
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
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });
});
