import { useState, useEffect, useRef, useCallback } from 'react';

interface SpeechRecognitionResultAlternative {
  transcript: string;
}

interface SpeechRecognitionResult {
  0: SpeechRecognitionResultAlternative;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResult>;
}

interface SpeechRecognitionErrorEventLike {
  error: string;
}

interface SpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onend: (() => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionConstructor = new () => SpeechRecognitionInstance;

declare global {
  interface Window {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  }
}

interface UseVoiceRecognitionOptions {
  lang?: string;
  onTranscript: (text: string) => void;
  onErrorMessage: (message: string) => void;
  onBeforeStart?: () => void;
}

export function useVoiceRecognition({
  lang = 'es-ES',
  onTranscript,
  onErrorMessage,
  onBeforeStart,
}: UseVoiceRecognitionOptions) {
  const [isListening, setIsListening] = useState(false);
  const [speechSupported, setSpeechSupported] = useState(true);

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const onTranscriptRef = useRef(onTranscript);
  const onErrorRef = useRef(onErrorMessage);
  const onBeforeStartRef = useRef(onBeforeStart);

  onTranscriptRef.current = onTranscript;
  onErrorRef.current = onErrorMessage;
  onBeforeStartRef.current = onBeforeStart;

  useEffect(() => {
    const RecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!RecognitionCtor) {
      setSpeechSupported(false);
      return;
    }

    const recognition = new RecognitionCtor();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = lang;

    recognition.onresult = (event) => {
      const transcriptText = event.results[event.resultIndex]?.[0]?.transcript;
      if (transcriptText) {
        onTranscriptRef.current(transcriptText);
      }
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognition.onerror = (event) => {
      console.error('Speech recognition error:', event.error);
      setIsListening(false);
      if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
        onErrorRef.current(
          'Señor, el acceso al micrófono fue denegado. Puede habilitarlo o escribir su orden abajo.'
        );
      } else if (event.error === 'audio-capture') {
        onErrorRef.current(
          'Señor, no detecto ningún micrófono conectado. Puede escribir su orden abajo.'
        );
      } else if (event.error === 'network') {
        onErrorRef.current(
          'Señor, el reconocimiento de voz encontró un problema de red. Puede escribir su orden abajo.'
        );
      }
    };

    recognitionRef.current = recognition;

    return () => {
      try {
        recognition.stop();
      } catch {
        // Ignore cleanup errors
      }
    };
  }, [lang]);

  const toggleListening = useCallback(() => {
    if (!speechSupported || !recognitionRef.current) {
      onErrorRef.current(
        'Señor, el reconocimiento de voz no está disponible en este navegador. Puede escribir su orden abajo.'
      );
      return;
    }

    if (isListening) {
      try {
        recognitionRef.current.stop();
      } catch {
        setIsListening(false);
      }
      return;
    }

    onBeforeStartRef.current?.();
    try {
      setIsListening(true);
      recognitionRef.current.start();
    } catch (err) {
      console.error('Failed to start speech recognition:', err);
      setIsListening(false);
    }
  }, [isListening, speechSupported]);

  return {
    isListening,
    speechSupported,
    toggleListening,
  };
}
