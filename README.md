# J.A.R.V.Y.S. · Asistente Multimodal IA

Asistente web inteligente inspirado en Stark Industries, construido con **React 19**, **Express**, **Tailwind CSS v4**, **NVIDIA NIM**, **OpenAI** y **Google Gemini API**.

## Funcionalidades

- **Núcleo & Chat Multimodal (híbrido):** soporta **NVIDIA NIM** (autodescubrimiento de modelos vivos como Nemotron Lightning / Ultra), **OpenAI** (`gpt-4.1-mini`, `gpt-4.1`, `o4-mini`) y **Google Gemini**, con streaming SSE, roles personalizables, persistencia local y renderizado Markdown.
- **Voz bidireccional:** reconocimiento de voz (Web Speech API) y síntesis de voz (Gemini Zephyr, OpenAI `gpt-4o-mini-tts` o fallback gratis del navegador).
- **Estudio Imagen:** creación y edición de imágenes con **Gemini** o **OpenAI (`gpt-image-1` / `dall-e-3`)**, además de soporte para **NVIDIA NIM (FLUX)**.
- **Módulo Gmail:** inicio de sesión con Google (Firebase Auth), búsqueda en bandeja y resúmenes generados por J.A.R.V.Y.S.
- **Mapa Táctico:** Google Maps Platform con autocompletado de lugares, geolocalización y cálculo de rutas.
- **Estudio Imagen y Video:** creación/edición de imágenes y generación/animación de video con polling asíncrono.

## Arquitectura

```text
├── server.ts                 # Punto de entrada Express (dev con Vite middleware / prod estático)
├── server/
│   ├── config.ts             # Proveedores (NVIDIA NIM / Gemini), modelos, límites y tools
│   ├── nvidia.ts             # Cliente NVIDIA NIM (OpenAI-compatible) con streaming SSE y tools
│   ├── gemini.ts             # Cliente Gemini, reintentos, historial, WAV y manejo de errores
│   ├── middleware.ts         # Cabeceras de seguridad, rate limiting y API guard opcional
│   └── routes/gemini.ts      # Endpoints /api/gemini/{chat,chat/stream,tts,image,video}
└── src/
    ├── App.tsx               # Shell principal y orquestación de módulos persistentes
    ├── hooks/                # useSpeech, useVoiceRecognition
    ├── components/           # GmailPanel, MapsPanel, MediaStudioPanel, ErrorBoundary, MarkdownText
    └── services/             # geminiService, gmailService, googleAuth
```

## Requisitos previos

- Node.js 20+ (o Bun)
- Clave de API de **NVIDIA NIM** (`NVIDIA_API_KEY`) y/o **Google Gemini** (`GEMINI_API_KEY`)
- Opcional: clave de Google Maps Platform (`VITE_GOOGLE_MAPS_API_KEY`) restringida por HTTP Referrer
- Opcional: proyecto Firebase con Google Auth + Gmail API habilitada para el módulo de correo

## Instalación y uso

1. Clona el repositorio e instala dependencias:
   ```bash
   npm install
   ```

2. Crea tu archivo `.env` a partir de `.env.example`:
   ```bash
   cp .env.example .env
   ```

3. Configura las variables en `.env` (puedes combinarlas):
   - `NVIDIA_API_KEY`: chat ultrarrápido con modelos Nemotron Lightning/Ultra de NVIDIA NIM.
   - `OPENAI_API_KEY`: creación/edición de imágenes (`gpt-image-1` / `dall-e-3`), voz neuronal (`gpt-4o-mini-tts`) y chat opcional (`AI_PROVIDER=openai`).
   - `GEMINI_API_KEY`: creación/edición de imágenes, **Estudio Video**, voz Zephyr y Google Search Grounding.
   - Overrides opcionales: `AI_PROVIDER`, `IMAGE_PROVIDER`, `TTS_PROVIDER`, `NVIDIA_MODEL`, `OPENAI_MODEL`, `OPENAI_IMAGE_MODEL`.
   - `VITE_GOOGLE_MAPS_API_KEY`: opcional, para el Mapa Táctico.
   - `PORT`: opcional (por defecto `3000`).
   - `JARVIS_API_SECRET`: opcional; si se define, protege `/api/gemini/*` exigiendo `x-api-key` o `Authorization: Bearer <secret>`.

4. Ejecuta en desarrollo:
   ```bash
   npm run dev
   ```

5. Compila y ejecuta en producción:
   ```bash
   npm run build
   npm start
   ```

## Scripts disponibles

| Comando | Descripción |
| --- | --- |
| `npm run dev` | Levanta Express + Vite HMR en modo desarrollo |
| `npm run build` | Genera el bundle de producción en `dist/` |
| `npm start` | Sirve `dist/` y la API en modo producción |
| `npm run typecheck` | Verifica tipos con TypeScript (`strict: true`) |
| `npm test` | Ejecuta las pruebas unitarias del backend (`node:test`) |
| `npm run clean` | Elimina `dist/` (multiplataforma) |

## Endpoints principales

- `GET /api/health` — estado del servidor y configuración de Gemini.
- `GET /api/config` — configuración pública para el cliente (`mapsApiKey`).
- `POST /api/gemini/chat` / `POST /api/gemini/chat/stream` — chat multi-turno (JSON y streaming SSE) con herramientas y búsqueda web.
- `POST /api/gemini/tts` — síntesis de voz en formato `audio/wav`.
- `POST /api/gemini/image` — creación y edición de imágenes.
- `POST /api/gemini/video` / `GET /api/gemini/video/:id` — generación y consulta de estado de video.
