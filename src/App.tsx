/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  useState,
  useEffect,
  useRef,
  useMemo,
  useCallback,
  lazy,
  Suspense,
  type FormEvent,
} from 'react';
import { motion, AnimatePresence } from 'motion/react';
import {
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  Shield,
  Zap,
  Clock,
  Globe,
  Terminal,
  Send,
  ExternalLink,
  Trash2,
  MapPin,
  Image as ImageIcon,
  Film,
  SlidersHorizontal,
  Search,
  Bot,
  Mail,
  Download,
  Loader2,
} from 'lucide-react';
import {
  getGeminiResponse,
  streamGeminiResponse,
  pollVideoGeneration,
  fetchPublicConfig,
  createTurnId,
  GeminiError,
  GeminiErrorType,
  type ChatModelId,
  type ChatProvider,
  type ChatTurn,
  type ImageProvider,
  type ModelOption,
} from './services/geminiService';
import { ErrorBoundary } from './components/ErrorBoundary';
import { MarkdownText } from './components/MarkdownText';
import { useSpeech } from './hooks/useSpeech';
import { useVoiceRecognition } from './hooks/useVoiceRecognition';

const MapsPanel = lazy(() =>
  import('./components/MapsPanel').then((m) => ({ default: m.MapsPanel }))
);
const MediaStudioPanel = lazy(() =>
  import('./components/MediaStudioPanel').then((m) => ({ default: m.MediaStudioPanel }))
);
const GmailPanel = lazy(() =>
  import('./components/GmailPanel').then((m) => ({ default: m.GmailPanel }))
);

function ModuleFallback({ label }: { label: string }) {
  return (
    <div className="bg-[#42d1f5]/5 border border-[#42d1f5]/20 rounded-lg p-10 flex items-center justify-center gap-2 text-xs text-[#42d1f5]/80">
      <Loader2 size={15} className="animate-spin" />
      <span>Cargando {label}...</span>
    </div>
  );
}

type ActiveTab = 'core' | 'maps' | 'image' | 'video' | 'gmail';

interface ActionLink {
  label: string;
  url: string;
}

const STORAGE_KEYS = {
  HISTORY: 'jarvis_chat_history_v1',
  SETTINGS: 'jarvis_chat_settings_v1',
} as const;

const DEFAULT_MODEL_OPTIONS: ModelOption[] = [
  { id: 'nvidia/nemotron-3-ultra-550b-a55b', label: 'Nemotron 3 Ultra', hint: 'Máxima potencia (Ultra)', provider: 'nvidia' },
  { id: 'nvidia/nemotron-3.5-lightning', label: 'Nemotron 3.5 Lightning', hint: 'Ultra rápido (Lightning)', provider: 'nvidia' },
  { id: 'nvidia/nemotron-3.5-super-120b-a12b', label: 'Nemotron 3.5 Super', hint: 'Equilibrado (Super)', provider: 'nvidia' },
  { id: 'nvidia/nemotron-3.5-bolt-e4b', label: 'Nemotron 3.5 Bolt', hint: 'Ligero y veloz (Bolt)', provider: 'nvidia' },
];

const ROLE_PRESETS: Array<{ id: string; label: string; instruction: string }> = [
  {
    id: 'jarvis',
    label: 'J.A.R.V.Y.S. (Asistente Stark)',
    instruction:
      "Eres J.A.R.V.Y.S., el asistente de inteligencia artificial personal de Tony Stark. Eres servicial, eficiente, con un tono calmado y profesional, llamando al usuario 'Señor'. Tus respuestas deben ser MUY cortas, directas y elegantes. Evita explicaciones largas a menos que se te pida. Mantén el estilo sofisticado de las películas de Iron Man. Responde siempre en español.",
  },
  {
    id: 'analyst',
    label: 'Analista Técnico',
    instruction:
      'Eres un ingeniero y analista técnico senior. Responde en español con precisión técnica, estructura clara y pasos accionables sin rodeos innecesarios.',
  },
  {
    id: 'researcher',
    label: 'Investigador Web',
    instruction:
      'Eres un investigador analítico especializado en síntesis de información verificada. Responde en español citando hechos concretos y manteniendo brevedad.',
  },
  {
    id: 'creative',
    label: 'Director Creativo',
    instruction:
      'Eres un director creativo experto en narrativa, diseño visual y cine. Responde en español con ideas originales, concretas y evocadoras.',
  },
];

function createInitialGreeting(): ChatTurn[] {
  return [
    {
      id: createTurnId(),
      role: 'jarvis',
      text: 'Sistemas en línea, Señor. Todos los módulos están operativos. ¿En qué puedo ayudarle hoy?',
    },
  ];
}

function loadSavedHistory(): ChatTurn[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.HISTORY);
    if (!raw) return createInitialGreeting();
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed) || parsed.length === 0) return createInitialGreeting();
    const valid = parsed
      .filter(
        (item): item is ChatTurn =>
          Boolean(item) &&
          typeof item === 'object' &&
          ((item as ChatTurn).role === 'user' || (item as ChatTurn).role === 'jarvis') &&
          typeof (item as ChatTurn).text === 'string'
      )
      .map((item) => ({
        ...item,
        id: typeof item.id === 'string' && item.id ? item.id : createTurnId(),
      }));
    return valid.length > 0 ? valid.slice(-40) : createInitialGreeting();
  } catch {
    return createInitialGreeting();
  }
}

interface SavedSettings {
  selectedModel: ChatModelId;
  useSearch: boolean;
  selectedRoleId: string;
  systemInstruction: string;
}

function loadSavedSettings(): SavedSettings {
  const defaults: SavedSettings = {
    selectedModel: DEFAULT_MODEL_OPTIONS[0].id,
    useSearch: false,
    selectedRoleId: 'jarvis',
    systemInstruction: ROLE_PRESETS[0].instruction,
  };
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.SETTINGS);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<SavedSettings>;
    return {
      selectedModel:
        typeof parsed.selectedModel === 'string' && parsed.selectedModel.trim()
          ? parsed.selectedModel
          : defaults.selectedModel,
      useSearch: Boolean(parsed.useSearch),
      selectedRoleId:
        typeof parsed.selectedRoleId === 'string'
          ? parsed.selectedRoleId
          : defaults.selectedRoleId,
      systemInstruction:
        typeof parsed.systemInstruction === 'string' && parsed.systemInstruction.trim()
          ? parsed.systemInstruction
          : defaults.systemInstruction,
    };
  } catch {
    return defaults;
  }
}

export default function App() {
  const initialSettings = useMemo(() => loadSavedSettings(), []);

  const [activeTab, setActiveTab] = useState<ActiveTab>('core');
  const [lastMediaTab, setLastMediaTab] = useState<'image' | 'video'>('image');
  const [visitedTabs, setVisitedTabs] = useState<Set<ActiveTab>>(() => new Set(['core']));
  const [mapsQuotaExceeded, setMapsQuotaExceeded] = useState(false);
  const [mapsApiKey, setMapsApiKey] = useState<string>(
    import.meta.env.VITE_GOOGLE_MAPS_API_KEY || ''
  );
  const [sharedImageUrl, setSharedImageUrl] = useState<string | null>(null);
  const [mapInitialQuery, setMapInitialQuery] = useState('');
  const [mapSearchTrigger, setMapSearchTrigger] = useState(0);
  const [gmailInitialQuery, setGmailInitialQuery] = useState('');
  const [gmailSearchTrigger, setGmailSearchTrigger] = useState(0);

  // System & HUD state
  const [isProcessing, setIsProcessing] = useState(false);
  const [isOnline, setIsOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const [currentTime, setCurrentTime] = useState(new Date().toLocaleTimeString());

  const [chatProvider, setChatProvider] = useState<ChatProvider>('nvidia');
  const [imageProvider, setImageProvider] = useState<ImageProvider>('openai');
  const [modelOptions, setModelOptions] = useState<ModelOption[]>(DEFAULT_MODEL_OPTIONS);

  // Chat configuration & multi-turn thread state
  const [selectedModel, setSelectedModel] = useState<ChatModelId>(
    initialSettings.selectedModel
  );
  const [useSearch, setUseSearch] = useState(initialSettings.useSearch);
  const [selectedRoleId, setSelectedRoleId] = useState(initialSettings.selectedRoleId);
  const [systemInstruction, setSystemInstruction] = useState(
    initialSettings.systemInstruction
  );
  const [showConfig, setShowConfig] = useState(false);

  const [textInput, setTextInput] = useState('');
  const [transcript, setTranscript] = useState('');
  const [actionLink, setActionLink] = useState<ActionLink | null>(null);
  const [history, setHistory] = useState<ChatTurn[]>(loadSavedHistory);

  const sessionId = useMemo(
    () => Math.random().toString(36).substring(2, 8).toUpperCase(),
    []
  );

  const { audioRef, isSpeaking, isMuted, speak, stopAudio, toggleMute } = useSpeech();

  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const historyRef = useRef<ChatTurn[]>(history);
  const selectedModelRef = useRef<ChatModelId>(selectedModel);
  const useSearchRef = useRef<boolean>(useSearch);
  const systemInstructionRef = useRef<string>(systemInstruction);
  const inlinePollTimersRef = useRef<Set<number>>(new Set());
  const processCommandRef = useRef<(command: string) => Promise<void>>(async () => {});

  const selectTab = useCallback((tab: ActiveTab) => {
    setActiveTab(tab);
    if (tab === 'image' || tab === 'video') {
      setLastMediaTab(tab);
    }
    setVisitedTabs((prev) => {
      if (prev.has(tab)) return prev;
      const next = new Set(prev);
      next.add(tab);
      return next;
    });
  }, []);

  const clearInlinePollTimers = useCallback(() => {
    for (const timerId of inlinePollTimersRef.current) {
      window.clearTimeout(timerId);
    }
    inlinePollTimersRef.current.clear();
  }, []);

  useEffect(() => {
    return () => {
      clearInlinePollTimers();
    };
  }, [clearInlinePollTimers]);

  useEffect(() => {
    historyRef.current = history;
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
    try {
      // Persist text turns only (strip large base64 media payloads & active polling IDs)
      const persistable = history.slice(-40).map((turn) => ({
        id: turn.id,
        role: turn.role,
        text: turn.text,
        sources: turn.sources,
        modelUsed: turn.modelUsed,
        navigateTab: turn.navigateTab,
      }));
      localStorage.setItem(STORAGE_KEYS.HISTORY, JSON.stringify(persistable));
    } catch {
      // Ignore storage quota errors
    }
  }, [history]);

  useEffect(() => {
    selectedModelRef.current = selectedModel;
    useSearchRef.current = useSearch;
    systemInstructionRef.current = systemInstruction;
    try {
      localStorage.setItem(
        STORAGE_KEYS.SETTINGS,
        JSON.stringify({ selectedModel, useSearch, selectedRoleId, systemInstruction })
      );
    } catch {
      // Ignore storage errors
    }
  }, [selectedModel, useSearch, selectedRoleId, systemInstruction]);

  useEffect(() => {
    const timer = setInterval(() => {
      setCurrentTime(new Date().toLocaleTimeString());
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  useEffect(() => {
    const handleQuotaExceeded = () => setMapsQuotaExceeded(true);
    window.addEventListener('gmp-quota-exceeded', handleQuotaExceeded);
    return () => {
      window.removeEventListener('gmp-quota-exceeded', handleQuotaExceeded);
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetchPublicConfig().then((cfg) => {
      if (!active || !cfg) return;
      if (cfg.mapsApiKey) {
        setMapsApiKey((prev) => prev || cfg.mapsApiKey);
      }
      setChatProvider(cfg.chatProvider);
      setImageProvider(cfg.imageProvider);
      if (Array.isArray(cfg.availableModels) && cfg.availableModels.length > 0) {
        setModelOptions(cfg.availableModels);
        setSelectedModel((prev) =>
          cfg.availableModels.some((m) => m.id === prev) ? prev : cfg.defaultModel
        );
      }
      if (cfg.chatProvider !== 'gemini') {
        setUseSearch(false);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const appendJarvisTurn = useCallback((turn: Omit<ChatTurn, 'id' | 'role'>) => {
    setHistory((prev) => [...prev, { id: createTurnId(), role: 'jarvis', ...turn }]);
  }, []);

  const processCommand = async (command: string) => {
    const trimmed = command.trim();
    if (!trimmed) return;

    const lowerCommand = trimmed.toLowerCase();
    const priorHistory = historyRef.current;
    setTranscript(trimmed);
    setActionLink(null);
    setHistory((prev) => [...prev, { id: createTurnId(), role: 'user', text: trimmed }]);

    // Local quick commands
    if (lowerCommand.includes('abre youtube')) {
      const msg = 'Abriendo YouTube, Señor.';
      setActionLink({ label: 'Abrir YouTube', url: 'https://www.youtube.com' });
      appendJarvisTurn({ text: msg });
      void speak(msg);
      return;
    }

    if (lowerCommand.includes('abre google')) {
      const msg = 'Accediendo a Google, Señor.';
      setActionLink({ label: 'Abrir Google', url: 'https://www.google.com' });
      appendJarvisTurn({ text: msg });
      void speak(msg);
      return;
    }

    if (
      lowerCommand === 'hora' ||
      lowerCommand.includes('qué hora es') ||
      lowerCommand.includes('que hora es') ||
      lowerCommand.includes('dime la hora')
    ) {
      const msg = `Señor, la hora actual es ${new Date().toLocaleTimeString()}.`;
      appendJarvisTurn({ text: msg });
      void speak(msg);
      return;
    }

    // Gemini Streaming Response
    const streamTurnId = createTurnId();
    let streamedStarted = false;

    const finalizeStreamTurn = (turn: Omit<ChatTurn, 'id' | 'role'>) => {
      if (streamedStarted) {
        setHistory((prev) =>
          prev.map((item) =>
            item.id === streamTurnId
              ? { id: streamTurnId, role: 'jarvis', ...turn }
              : item
          )
        );
      } else {
        appendJarvisTurn(turn);
      }
    };

    try {
      setIsProcessing(true);
      const result = await streamGeminiResponse(
        trimmed,
        priorHistory,
        {
          model: selectedModelRef.current,
          systemInstruction: systemInstructionRef.current,
          useSearch: useSearchRef.current,
        },
        (chunkText) => {
          if (!streamedStarted) {
            streamedStarted = true;
            setHistory((prev) => [
              ...prev,
              {
                id: streamTurnId,
                role: 'jarvis',
                text: chunkText,
                modelUsed: useSearchRef.current
                  ? 'gemini-4-hydrogen'
                  : selectedModelRef.current,
              },
            ]);
          } else {
            setHistory((prev) =>
              prev.map((item) =>
                item.id === streamTurnId
                  ? { ...item, text: item.text + chunkText }
                  : item
              )
            );
          }
        }
      );

      if (result.imageUrl) {
        setSharedImageUrl(result.imageUrl);
        finalizeStreamTurn({
          text: result.text || 'Imagen generada, Señor.',
          imageUrl: result.imageUrl,
          sources: result.sources,
          modelUsed: result.modelUsed,
          navigateTab: { label: 'Abrir en Estudio Imagen', tab: 'image' },
        });
        void speak(result.text || 'Imagen generada, Señor.');
      } else if (result.videoInteractionId) {
        const interactionId = result.videoInteractionId;
        finalizeStreamTurn({
          text: result.text,
          videoUrl: result.videoUrl,
          videoInteractionId: result.videoUrl ? undefined : interactionId,
          modelUsed: result.modelUsed,
        });
        void speak(result.text);

        if (!result.videoUrl) {
          const schedulePoll = (attempts: number) => {
            const timerId = window.setTimeout(async () => {
              inlinePollTimersRef.current.delete(timerId);
              if (attempts > 60) {
                setHistory((prev) =>
                  prev.map((item) =>
                    item.videoInteractionId === interactionId
                      ? {
                          ...item,
                          videoInteractionId: undefined,
                          text: 'Tiempo de espera agotado al generar el video, Señor.',
                        }
                      : item
                  )
                );
                return;
              }
              try {
                const statusRes = await pollVideoGeneration(interactionId);
                if (statusRes.status === 'completed' && statusRes.videoUrl) {
                  setHistory((prev) =>
                    prev.map((item) =>
                      item.videoInteractionId === interactionId
                        ? {
                            ...item,
                            videoInteractionId: undefined,
                            videoUrl: statusRes.videoUrl,
                            text: 'Señor, el video ya está listo.',
                          }
                        : item
                    )
                  );
                  void speak('Señor, el video ya está listo.');
                } else {
                  schedulePoll(attempts + 1);
                }
              } catch {
                setHistory((prev) =>
                  prev.map((item) =>
                    item.videoInteractionId === interactionId
                      ? {
                          ...item,
                          videoInteractionId: undefined,
                          text: 'Señor, ocurrió un error al completar el video.',
                        }
                      : item
                  )
                );
              }
            }, 4000);
            inlinePollTimersRef.current.add(timerId);
          };

          schedulePoll(1);
        }
      } else if (result.clientAction?.type === 'gmail_search') {
        const gmailQuery = result.clientAction.query;
        setGmailInitialQuery(gmailQuery);
        setGmailSearchTrigger((n) => n + 1);

        const [{ getAccessToken, clearAccessToken }, { searchGmailMessages, GmailAuthError }] =
          await Promise.all([
            import('./services/googleAuth'),
            import('./services/gmailService'),
          ]);

        const token = await getAccessToken();
        if (!token) {
          const authMsg =
            'Señor, aún no ha iniciado sesión en Gmail. Entre en la pestaña Correo para conectar su cuenta y buscar sus mensajes.';
          finalizeStreamTurn({
            text: authMsg,
            modelUsed: result.modelUsed,
            navigateTab: { label: 'Ir a Correo (Gmail)', tab: 'gmail' },
          });
          void speak(authMsg);
        } else {
          try {
            const found = await searchGmailMessages(token, gmailQuery, 3);
            if (found.length === 0) {
              const noneMsg = gmailQuery
                ? `No encontré correos relacionados con "${gmailQuery}", Señor.`
                : 'No encontré correos recientes en su bandeja, Señor.';
              finalizeStreamTurn({
                text: noneMsg,
                navigateTab: { label: 'Abrir Correo', tab: 'gmail' },
              });
              void speak(noneMsg);
            } else {
              const latest = found[0];
              const summaryRes = await getGeminiResponse(
                `Resume este correo en español de forma breve, clara y directa (menciona remitente, asunto, fecha y puntos clave):\n\nDe: ${latest.from}\nAsunto: ${latest.subject}\nFecha: ${latest.date}\n\nContenido:\n${latest.body.slice(0, 5000)}`,
                [],
                { disableTools: true }
              );
              const finalSummary =
                summaryRes.text ||
                `Último correo encontrado: ${latest.subject} (de ${latest.from}).`;
              finalizeStreamTurn({
                text: finalSummary,
                modelUsed: summaryRes.modelUsed,
                navigateTab: { label: 'Ver en Correo', tab: 'gmail' },
              });
              void speak(finalSummary);
            }
          } catch (gmailErr) {
            if (gmailErr instanceof GmailAuthError) {
              clearAccessToken();
            }
            const errMsg =
              gmailErr instanceof Error
                ? gmailErr.message
                : 'No pude consultar su correo, Señor.';
            finalizeStreamTurn({
              text: errMsg,
              navigateTab: { label: 'Conectar Correo', tab: 'gmail' },
            });
            void speak(errMsg);
          }
        }
      } else if (result.clientAction?.type === 'open_map') {
        const mapQ = result.clientAction.query;
        if (mapQ) {
          setMapInitialQuery(mapQ);
          setMapSearchTrigger((n) => n + 1);
        }
        finalizeStreamTurn({
          text: result.text,
          modelUsed: result.modelUsed,
          navigateTab: { label: 'Abrir Mapa Táctico', tab: 'maps' },
        });
        void speak(result.text);
      } else if (result.text) {
        finalizeStreamTurn({
          text: result.text,
          sources: result.sources,
          modelUsed: result.modelUsed,
        });
        void speak(result.text);
      } else {
        finalizeStreamTurn({
          text: 'Señor, no he recibido respuesta del núcleo de procesamiento.',
        });
      }
    } catch (error) {
      let errorMsg = 'Lo siento Señor, mis servidores de procesamiento han encontrado un error.';

      if (error instanceof GeminiError) {
        switch (error.type) {
          case GeminiErrorType.QUOTA:
            errorMsg = error.message;
            break;
          case GeminiErrorType.NETWORK:
            errorMsg =
              'Señor, hay una falla en mi conexión a la red. Por favor, verifique su enlace de comunicaciones.';
            break;
          case GeminiErrorType.API_KEY:
            errorMsg =
              error.message ||
              'Señor, las credenciales de la API parecen ser inválidas o faltantes. Verifique NVIDIA_API_KEY o GEMINI_API_KEY en el servidor.';
            break;
          case GeminiErrorType.SAFETY:
            errorMsg =
              'Señor, los protocolos de seguridad han bloqueado esa consulta por contenido potencialmente sensible.';
            break;
          default:
            errorMsg = error.message;
        }
      }

      finalizeStreamTurn({ text: errorMsg });
      void speak(errorMsg);
    } finally {
      setIsProcessing(false);
    }
  };

  processCommandRef.current = processCommand;

  const { isListening, toggleListening } = useVoiceRecognition({
    lang: 'es-ES',
    onTranscript: (text) => {
      void processCommandRef.current(text);
    },
    onErrorMessage: (message) => {
      appendJarvisTurn({ text: message });
    },
    onBeforeStart: () => {
      stopAudio();
      setTranscript('');
    },
  });

  const handleTextSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!textInput.trim() || isProcessing) return;
    const cmd = textInput.trim();
    setTextInput('');
    void processCommand(cmd);
  };

  const clearHistory = () => {
    stopAudio();
    clearInlinePollTimers();
    setTranscript('');
    setActionLink(null);
    setHistory([
      {
        id: createTurnId(),
        role: 'jarvis',
        text: 'Memoria de sesión reiniciada, Señor. Estoy a su disposición.',
      },
    ]);
  };

  const handleRoleChange = (roleId: string) => {
    setSelectedRoleId(roleId);
    const found = ROLE_PRESETS.find((r) => r.id === roleId);
    if (found) {
      setSystemInstruction(found.instruction);
    }
  };

  const mediaStudioMounted = visitedTabs.has('image') || visitedTabs.has('video');
  const isMediaTabActive = activeTab === 'image' || activeTab === 'video';

  return (
    <div className="min-h-screen bg-[#050505] text-[#42d1f5] font-mono selection:bg-[#42d1f5]/30 flex flex-col overflow-x-hidden">
      <audio ref={audioRef} className="hidden" />

      {mapsQuotaExceeded && (
        <div className="bg-amber-950/90 border-b border-amber-400/40 text-amber-100 px-4 py-2.5 text-xs md:text-sm text-center sticky top-0 z-50 shadow-sm font-sans">
          <span>
            Cuota o autenticación de Google Maps Platform alcanzada. Verifique su clave{' '}
            <code className="px-1 py-0.5 rounded bg-black/40">VITE_GOOGLE_MAPS_API_KEY</code>{' '}
            en Google Cloud Console.
          </span>
        </div>
      )}

      {/* Background Grid */}
      <div
        className="fixed inset-0 opacity-10 pointer-events-none"
        style={{
          backgroundImage: 'radial-gradient(#42d1f5 1px, transparent 1px)',
          backgroundSize: '40px 40px',
        }}
      />

      {/* Top HUD Bar */}
      <header className="relative z-20 w-full max-w-5xl mx-auto px-4 pt-5 pb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="hidden sm:flex items-center gap-4 text-[11px] opacity-60">
          <span className="flex items-center gap-1.5">
            <Shield size={13} />
            SISTEMAS: ACTIVOS
          </span>
          <span className="flex items-center gap-1.5">
            <Zap size={13} />
            MOTOR:{' '}
            {chatProvider === 'nvidia'
              ? 'NVIDIA NIM'
              : chatProvider === 'openai'
              ? 'OPENAI'
              : 'GEMINI'}
          </span>
        </div>

        <div className="text-center mx-auto sm:mx-0">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-[0.22em] text-white">
            J.A.R.V.Y.S.
          </h1>
          <p className="text-[9px] uppercase tracking-[0.35em] opacity-50">
            Stark Command Center
          </p>
        </div>

        <div className="hidden sm:flex items-center gap-4 text-[11px] opacity-60">
          <span className="flex items-center gap-1.5">
            <Clock size={13} />
            {currentTime}
          </span>
          <span
            className={`flex items-center gap-1.5 ${isOnline ? '' : 'text-amber-300 opacity-100'}`}
          >
            <Globe size={13} />
            RED: {isOnline ? 'ESTABLE' : 'SIN CONEXIÓN'}
          </span>
        </div>
      </header>

      {/* Primary Module Tabs */}
      <nav
        aria-label="Módulos de J.A.R.V.Y.S."
        className="relative z-20 w-full max-w-4xl mx-auto px-4 mb-5"
      >
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 bg-[#42d1f5]/5 border border-[#42d1f5]/20 p-1.5 rounded-lg backdrop-blur-md">
          {(
            [
              { id: 'core', label: 'Núcleo & Chat', Icon: Bot },
              { id: 'gmail', label: 'Correo', Icon: Mail },
              { id: 'maps', label: 'Mapa Táctico', Icon: MapPin },
              { id: 'image', label: 'Estudio Imagen', Icon: ImageIcon },
              { id: 'video', label: 'Estudio Video', Icon: Film },
            ] as const
          ).map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => selectTab(id)}
              aria-current={activeTab === id ? 'page' : undefined}
              className={`py-2 px-3 rounded text-xs uppercase tracking-wider flex items-center justify-center gap-2 cursor-pointer transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#42d1f5] ${
                activeTab === id
                  ? 'bg-[#42d1f5]/20 border border-[#42d1f5] text-white'
                  : 'border border-transparent text-[#42d1f5]/70 hover:text-white hover:bg-[#42d1f5]/10'
              }`}
            >
              <Icon size={14} />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </nav>

      {/* Main Content Area */}
      <main className="relative z-10 flex-1 w-full max-w-4xl mx-auto px-4 pb-24">
        {/* Core Tab */}
        <section className={activeTab === 'core' ? 'flex flex-col items-center space-y-6' : 'hidden'}>
          {/* Voice Core Visualizer */}
          <div className="pt-2 pb-1 flex flex-col items-center">
            <button
              type="button"
              onClick={toggleListening}
              aria-label={isListening ? 'Detener escucha' : 'Activar micrófono'}
              className="relative group cursor-pointer rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#42d1f5] focus-visible:ring-offset-4 focus-visible:ring-offset-[#050505]"
            >
              <motion.div
                animate={{ rotate: 360 }}
                transition={{ duration: 20, repeat: Infinity, ease: 'linear' }}
                className="absolute -inset-6 border border-[#42d1f5]/20 rounded-full pointer-events-none"
              />
              <motion.div
                animate={{ rotate: -360 }}
                transition={{ duration: 15, repeat: Infinity, ease: 'linear' }}
                className="absolute -inset-3 border border-dashed border-[#42d1f5]/40 rounded-full pointer-events-none"
              />

              <div
                className={`w-32 h-32 sm:w-36 sm:h-36 rounded-full flex items-center justify-center relative bg-black border-2 transition-all duration-500 ${
                  isListening
                    ? 'border-[#42d1f5] shadow-[0_0_50px_rgba(66,209,245,0.4)]'
                    : isProcessing
                    ? 'border-[#42d1f5]/80 shadow-[0_0_30px_rgba(66,209,245,0.25)]'
                    : 'border-[#42d1f5]/30 group-hover:border-[#42d1f5]/70'
                }`}
              >
                <AnimatePresence mode="wait">
                  {isListening ? (
                    <motion.div
                      key="listening"
                      initial={{ scale: 0.8, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      exit={{ scale: 0.8, opacity: 0 }}
                      className="flex gap-1"
                    >
                      {[0, 1, 2, 3, 4].map((i) => (
                        <motion.div
                          key={i}
                          animate={{ height: [8, 32, 8] }}
                          transition={{ duration: 0.5, repeat: Infinity, delay: i * 0.1 }}
                          className="w-1 bg-[#42d1f5] rounded-full"
                        />
                      ))}
                    </motion.div>
                  ) : isProcessing ? (
                    <motion.div
                      key="processing"
                      animate={{ rotate: 360 }}
                      transition={{ duration: 1.2, repeat: Infinity, ease: 'linear' }}
                      className="w-10 h-10 rounded-full border-2 border-[#42d1f5]/20 border-t-[#42d1f5]"
                    />
                  ) : isSpeaking ? (
                    <motion.div
                      key="speaking"
                      animate={{ scale: [1, 1.1, 1] }}
                      transition={{ duration: 0.5, repeat: Infinity }}
                      className="text-[#42d1f5]"
                    >
                      <Volume2 size={36} strokeWidth={1.2} />
                    </motion.div>
                  ) : (
                    <motion.div
                      key="idle"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="text-[#42d1f5]/60 group-hover:text-[#42d1f5] transition-colors"
                    >
                      <Mic size={36} strokeWidth={1.2} />
                    </motion.div>
                  )}
                </AnimatePresence>

                {isListening && (
                  <motion.div
                    animate={{ top: ['0%', '100%', '0%'] }}
                    transition={{ duration: 2, repeat: Infinity }}
                    className="absolute left-0 right-0 h-1 bg-[#42d1f5]/50 blur-sm z-20"
                  />
                )}
              </div>
            </button>
          </div>

          {/* Chatbot Controls & Multi-turn Console */}
          <div className="w-full space-y-3">
            {/* Model Selector, Google Search Toggle, Role Config */}
            <div className="bg-[#42d1f5]/5 border border-[#42d1f5]/20 rounded-lg p-3 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <label
                    htmlFor="model-select"
                    className="text-[10px] uppercase tracking-widest opacity-60"
                  >
                    Modelo:
                  </label>
                  <select
                    id="model-select"
                    value={useSearch && chatProvider === 'gemini' ? 'gemini-4-hydrogen' : selectedModel}
                    disabled={useSearch && chatProvider === 'gemini'}
                    onChange={(e) => setSelectedModel(e.target.value as ChatModelId)}
                    className="bg-black/70 border border-[#42d1f5]/30 rounded px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-[#42d1f5] disabled:opacity-70"
                  >
                    {modelOptions.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label} · {m.hint}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setUseSearch((prev) => !prev)}
                    disabled={chatProvider !== 'gemini'}
                    title={
                      chatProvider !== 'gemini'
                        ? 'Google Search Grounding requiere usar Gemini como proveedor'
                        : 'Activar búsqueda web en tiempo real'
                    }
                    aria-pressed={useSearch && chatProvider === 'gemini'}
                    className={`px-3 py-1.5 rounded border text-xs flex items-center gap-1.5 transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                      useSearch && chatProvider === 'gemini'
                        ? 'bg-[#42d1f5]/25 border-[#42d1f5] text-white cursor-pointer'
                        : 'bg-black/40 border-[#42d1f5]/25 text-[#42d1f5]/80 hover:border-[#42d1f5]/60 cursor-pointer'
                    }`}
                  >
                    <Search size={12} />
                    <span>Búsqueda Google: {useSearch && chatProvider === 'gemini' ? 'ON' : 'OFF'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => setShowConfig((prev) => !prev)}
                    aria-expanded={showConfig}
                    className={`px-3 py-1.5 rounded border text-xs flex items-center gap-1.5 cursor-pointer transition-colors ${
                      showConfig
                        ? 'bg-[#42d1f5]/20 border-[#42d1f5] text-white'
                        : 'bg-black/40 border-[#42d1f5]/25 text-[#42d1f5]/80 hover:border-[#42d1f5]/60'
                    }`}
                  >
                    <SlidersHorizontal size={12} />
                    <span>Rol / Instrucción</span>
                  </button>

                  <button
                    type="button"
                    onClick={clearHistory}
                    title="Reiniciar conversación"
                    className="px-2.5 py-1.5 rounded border border-[#42d1f5]/25 bg-black/40 hover:border-[#42d1f5]/60 text-xs flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 size={12} />
                    <span className="hidden sm:inline">Limpiar</span>
                  </button>
                </div>
              </div>

              {useSearch && (
                <p className="text-[11px] text-[#42d1f5]/80">
                  Búsqueda en tiempo real activa con <span className="text-white">gemini-4-hydrogen</span> y fuentes web verificadas.
                </p>
              )}

              {showConfig && (
                <div className="pt-2 border-t border-[#42d1f5]/15 space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[10px] uppercase tracking-wider opacity-60">
                      Rol predefinido:
                    </span>
                    <select
                      value={selectedRoleId}
                      onChange={(e) => handleRoleChange(e.target.value)}
                      className="bg-black/70 border border-[#42d1f5]/25 rounded px-2.5 py-1 text-xs text-white focus:outline-none focus:border-[#42d1f5]"
                    >
                      {ROLE_PRESETS.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.label}
                        </option>
                      ))}
                      <option value="custom">Personalizado</option>
                    </select>
                  </div>
                  <textarea
                    rows={2}
                    value={systemInstruction}
                    onChange={(e) => {
                      setSelectedRoleId('custom');
                      setSystemInstruction(e.target.value);
                    }}
                    placeholder="Instrucciones del sistema para el asistente..."
                    className="w-full bg-black/60 border border-[#42d1f5]/25 rounded px-3 py-2 text-xs text-white placeholder-[#42d1f5]/40 focus:outline-none focus:border-[#42d1f5]"
                  />
                </div>
              )}
            </div>

            {/* Scrollable Multi-Turn Conversation Thread */}
            <div className="bg-[#42d1f5]/5 border border-[#42d1f5]/20 rounded-lg p-4 backdrop-blur-md">
              <div className="flex items-center justify-between mb-3 text-[10px] uppercase tracking-widest opacity-60">
                <div className="flex items-center gap-2">
                  <Terminal size={12} />
                  <span>Hilo de Conversación ({history.length})</span>
                </div>
                <span>ID: {sessionId}</span>
              </div>

              <div
                ref={chatScrollRef}
                className="max-h-72 overflow-y-auto space-y-3 pr-1"
              >
                {history.map((entry) => (
                  <div
                    key={entry.id}
                    className={`rounded-lg p-3 text-sm leading-relaxed ${
                      entry.role === 'user'
                        ? 'bg-white/5 border border-white/10 text-white ml-8'
                        : 'bg-black/45 border border-[#42d1f5]/20 text-[#42d1f5] mr-4'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[10px] uppercase tracking-wider opacity-55 mb-1">
                      <span>{entry.role === 'user' ? 'Señor' : 'J.A.R.V.Y.S.'}</span>
                      {entry.modelUsed && <span>{entry.modelUsed}</span>}
                    </div>

                    {entry.role === 'jarvis' ? (
                      <MarkdownText content={entry.text} />
                    ) : (
                      <p className="whitespace-pre-wrap">{entry.text}</p>
                    )}

                    {entry.imageUrl && (
                      <div className="mt-3 space-y-2">
                        <div className="rounded-lg overflow-hidden border border-[#42d1f5]/35 bg-black flex justify-center">
                          <img
                            src={entry.imageUrl}
                            alt="Imagen generada por J.A.R.V.Y.S."
                            className="max-h-72 object-contain"
                          />
                        </div>
                        <div className="flex flex-wrap gap-2">
                          <a
                            href={entry.imageUrl}
                            download="jarvis_imagen.png"
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#42d1f5]/35 text-[11px] hover:bg-[#42d1f5]/15"
                          >
                            <Download size={12} />
                            <span>Descargar</span>
                          </a>
                        </div>
                      </div>
                    )}

                    {entry.videoInteractionId && !entry.videoUrl && (
                      <div className="mt-2.5 flex items-center gap-2 text-xs text-[#42d1f5]">
                        <Loader2 size={14} className="animate-spin" />
                        <span>Renderizando video en el núcleo Stark...</span>
                      </div>
                    )}

                    {entry.videoUrl && (
                      <div className="mt-3 space-y-2">
                        <video
                          src={entry.videoUrl}
                          controls
                          autoPlay
                          muted
                          loop
                          playsInline
                          className="w-full max-h-72 rounded-lg border border-[#42d1f5]/35 bg-black"
                        />
                        <a
                          href={entry.videoUrl}
                          download="jarvis_video.mp4"
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#42d1f5]/35 text-[11px] hover:bg-[#42d1f5]/15"
                        >
                          <Download size={12} />
                          <span>Descargar MP4</span>
                        </a>
                      </div>
                    )}

                    {entry.navigateTab && (
                      <div className="mt-2.5">
                        <button
                          type="button"
                          onClick={() => selectTab(entry.navigateTab!.tab)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-[#42d1f5]/40 bg-[#42d1f5]/15 hover:bg-[#42d1f5]/25 text-xs text-white cursor-pointer transition-colors"
                        >
                          <span>{entry.navigateTab.label}</span>
                        </button>
                      </div>
                    )}

                    {entry.sources && entry.sources.length > 0 && (
                      <div className="mt-2.5 pt-2 border-t border-[#42d1f5]/15 space-y-1">
                        <span className="text-[10px] uppercase tracking-wider opacity-60 block">
                          Fuentes de Google Search:
                        </span>
                        <div className="flex flex-wrap gap-1.5">
                          {entry.sources.map((src) => (
                            <a
                              key={src.uri}
                              href={src.uri}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#42d1f5]/30 bg-[#42d1f5]/10 text-[11px] text-white/90 hover:bg-[#42d1f5]/20 transition-colors"
                            >
                              <span className="max-w-[200px] truncate">{src.title}</span>
                              <ExternalLink size={10} />
                            </a>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ))}

                {isProcessing && (
                  <div className="rounded-lg p-3 text-xs bg-black/40 border border-[#42d1f5]/20 text-[#42d1f5]/80 mr-4 animate-pulse">
                    Procesando solicitud en el núcleo Stark...
                  </div>
                )}
              </div>

              {actionLink && (
                <div className="mt-3 pt-3 border-t border-[#42d1f5]/15">
                  <a
                    href={actionLink.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs uppercase tracking-wider border border-[#42d1f5]/40 rounded hover:bg-[#42d1f5]/15 transition-colors"
                  >
                    <span>{actionLink.label}</span>
                    <ExternalLink size={12} />
                  </a>
                </div>
              )}
            </div>

            {transcript && (
              <div className="flex justify-end">
                <div className="bg-white/5 border border-white/10 px-4 py-1.5 rounded text-white/60 text-xs italic">
                  Última entrada: &ldquo;{transcript}&rdquo;
                </div>
              </div>
            )}

            {/* Direct Text Command Input */}
            <form onSubmit={handleTextSubmit} className="flex gap-2">
              <input
                type="text"
                value={textInput}
                onChange={(e) => setTextInput(e.target.value)}
                placeholder="Escriba una consulta o comando para J.A.R.V.Y.S., Señor..."
                disabled={isProcessing}
                className="flex-1 bg-[#42d1f5]/5 border border-[#42d1f5]/25 rounded-lg px-4 py-3 text-sm text-white placeholder-[#42d1f5]/40 focus:outline-none focus:border-[#42d1f5] transition-colors disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!textInput.trim() || isProcessing}
                aria-label="Enviar comando"
                className="px-4 py-3 rounded-lg border border-[#42d1f5]/40 bg-[#42d1f5]/10 hover:bg-[#42d1f5]/25 disabled:opacity-30 disabled:cursor-not-allowed transition-colors cursor-pointer flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#42d1f5]"
              >
                <Send size={16} />
              </button>
            </form>
          </div>
        </section>

        {/* Persistent lazily-mounted & code-split panels */}
        {visitedTabs.has('gmail') && (
          <section className={activeTab === 'gmail' ? '' : 'hidden'}>
            <ErrorBoundary fallbackTitle="Error en el módulo Gmail">
              <Suspense fallback={<ModuleFallback label="módulo Gmail" />}>
                <GmailPanel
                  initialQuery={gmailInitialQuery}
                  searchTrigger={gmailSearchTrigger}
                />
              </Suspense>
            </ErrorBoundary>
          </section>
        )}

        {visitedTabs.has('maps') && (
          <section className={activeTab === 'maps' ? '' : 'hidden'}>
            <ErrorBoundary fallbackTitle="Error en el Mapa Táctico">
              <Suspense fallback={<ModuleFallback label="Mapa Táctico" />}>
                <MapsPanel
                  apiKey={mapsApiKey}
                  initialQuery={mapInitialQuery}
                  searchTrigger={mapSearchTrigger}
                />
              </Suspense>
            </ErrorBoundary>
          </section>
        )}

        {mediaStudioMounted && (
          <section className={isMediaTabActive ? '' : 'hidden'}>
            <ErrorBoundary fallbackTitle="Error en el Estudio Multimedia">
              <Suspense fallback={<ModuleFallback label="Estudio Multimedia" />}>
                <MediaStudioPanel
                  initialTab={lastMediaTab}
                  sharedImageUrl={sharedImageUrl}
                  onImageGenerated={setSharedImageUrl}
                  imageProvider={imageProvider}
                />
              </Suspense>
            </ErrorBoundary>
          </section>
        )}
      </main>

      {/* Footer Status & Voice Controls */}
      <footer className="relative z-10 w-full max-w-4xl mx-auto px-4 pb-6 flex justify-between items-center text-[10px] uppercase tracking-[0.2em] opacity-30">
        <span>Stark Industries v9.0</span>
        <span>Protocolo: Multimodal Integrado</span>
        <span>ID: {sessionId}</span>
      </footer>

      {activeTab === 'core' && (
        <div className="fixed bottom-5 right-5 flex gap-3 z-30">
          <button
            type="button"
            onClick={toggleListening}
            aria-label={isListening ? 'Detener micrófono' : 'Activar micrófono'}
            title={isListening ? 'Detener escucha' : 'Hablar con J.A.R.V.Y.S.'}
            className={`p-3.5 rounded-full border transition-all duration-300 cursor-pointer shadow-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#42d1f5] ${
              isListening
                ? 'bg-[#42d1f5] text-black border-[#42d1f5]'
                : 'bg-black/90 border-[#42d1f5]/40 hover:border-[#42d1f5]'
            }`}
          >
            {isListening ? <MicOff size={18} /> : <Mic size={18} />}
          </button>
          <button
            type="button"
            onClick={toggleMute}
            aria-label={isMuted ? 'Activar audio' : 'Silenciar audio'}
            title={isMuted ? 'Activar voz' : 'Silenciar voz'}
            className={`p-3.5 rounded-full border transition-all cursor-pointer shadow-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#42d1f5] ${
              isMuted
                ? 'bg-[#42d1f5]/20 border-[#42d1f5] text-white'
                : 'bg-black/90 border-[#42d1f5]/40 hover:border-[#42d1f5]'
            }`}
          >
            {isMuted ? <VolumeX size={18} /> : <Volume2 size={18} />}
          </button>
        </div>
      )}
    </div>
  );
}
