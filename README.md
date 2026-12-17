# J.A.R.V.Y.S. · Asistente Multimodal IA

Asistente web inteligente inspirado en Stark Industries, construido con **React 19**, **Express**, **Tailwind CSS v4**, **NVIDIA NIM** y **Google Gemini API**.

## Funcionalidades

- **Núcleo & Chat Multimodal:** soporte para **NVIDIA NIM** (`Llama 3.3 70B`, `Qwen 2.5 72B`, `Nemotron 70B`, `DeepSeek R1` o cualquier modelo vía `NVIDIA_MODEL`) y **Google Gemini**, con streaming SSE, roles personalizables, persistencia local del historial y renderizado Markdown.
- **Voz bidireccional:** reconocimiento de voz (Web Speech API) y síntesis de voz (Web Speech gratis en el navegador por defecto, o Gemini TTS si se configura `GEMINI_API_KEY`).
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

3. Configura las variables en `.env`:
   - `NVIDIA_API_KEY`: clave de NVIDIA NIM (`nvapi-...`). Al configurarla, el chat, streaming y herramientas (`open_map`, `search_gmail`) usan NVIDIA NIM automáticamente.
   - `NVIDIA_MODEL`: opcional, sobrescribe el modelo predeterminado (`meta/llama-3.3-70b-instruct`).
   - `AI_PROVIDER`: opcional (`nvidia` o `gemini`) si tienes ambas claves configuradas.
   - `GEMINI_API_KEY`: opcional; habilita chat Gemini, Gemini TTS, Google Search Grounding y los estudios de Imagen/Video.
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
