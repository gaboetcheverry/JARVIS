import crypto from "node:crypto";
import type { NextFunction, Request, Response } from "express";

export function securityHeaders(_req: Request, res: Response, next: NextFunction) {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Permissions-Policy", "microphone=(self), geolocation=(self)");
  next();
}

export function requireApiAccess(req: Request, res: Response, next: NextFunction) {
  const configuredSecret = process.env.JARVIS_API_SECRET?.trim();
  if (!configuredSecret) {
    next();
    return;
  }

  const headerKey = req.header("x-api-key") || "";
  const authHeader = req.header("authorization") || "";
  const bearerToken = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
  const candidate = headerKey || bearerToken;

  const expectedBuf = Buffer.from(configuredSecret);
  const candidateBuf = Buffer.from(candidate);
  const isValid =
    candidateBuf.length === expectedBuf.length &&
    crypto.timingSafeEqual(candidateBuf, expectedBuf);

  if (!isValid) {
    res.status(401).json({
      errorType: "API_KEY",
      message: "Acceso denegado, Señor. Se requiere autorización válida para usar la API.",
    });
    return;
  }

  next();
}

interface RateLimitOptions {
  windowMs: number;
  max: number;
  message?: string;
}

interface BucketEntry {
  count: number;
  resetAt: number;
}

export function createRateLimiter({ windowMs, max, message }: RateLimitOptions) {
  const buckets = new Map<string, BucketEntry>();

  const cleanup = setInterval(() => {
    const now = Date.now();
    for (const [key, entry] of buckets.entries()) {
      if (entry.resetAt <= now) {
        buckets.delete(key);
      }
    }
  }, Math.max(windowMs, 60_000));
  cleanup.unref();

  return (req: Request, res: Response, next: NextFunction) => {
    const ip = req.ip || req.socket.remoteAddress || "unknown";
    const now = Date.now();
    const existing = buckets.get(ip);

    if (!existing || existing.resetAt <= now) {
      buckets.set(ip, { count: 1, resetAt: now + windowMs });
      next();
      return;
    }

    if (existing.count >= max) {
      const retryAfterSec = Math.max(1, Math.ceil((existing.resetAt - now) / 1000));
      res.setHeader("Retry-After", String(retryAfterSec));
      res.status(429).json({
        errorType: "QUOTA",
        message:
          message ||
          `Señor, demasiadas solicitudes en poco tiempo. Intente nuevamente en ${retryAfterSec} segundos.`,
      });
      return;
    }

    existing.count += 1;
    next();
  };
}
