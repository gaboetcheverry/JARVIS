import { useState, useRef, useEffect, useCallback } from 'react';
import { getGeminiTTS } from '../services/geminiService';

const MUTE_STORAGE_KEY = 'jarvis_muted';

export function useSpeech() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isMuted, setIsMuted] = useState<boolean>(() => {
    try {
      return localStorage.getItem(MUTE_STORAGE_KEY) === 'true';
    } catch {
      return false;
    }
  });

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const isMutedRef = useRef(isMuted);
  const speakTokenRef = useRef(0);

  useEffect(() => {
    isMutedRef.current = isMuted;
    try {
      localStorage.setItem(MUTE_STORAGE_KEY, String(isMuted));
    } catch {
      // Ignore storage errors
    }
  }, [isMuted]);

  const stopAudio = useCallback(() => {
    speakTokenRef.current += 1;
    if (audioRef.current) {
      audioRef.current.pause();
      const oldUrl = audioRef.current.src;
      if (oldUrl.startsWith('blob:')) {
        URL.revokeObjectURL(oldUrl);
      }
      audioRef.current.src = '';
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  }, []);

  useEffect(() => {
    return () => {
      stopAudio();
    };
  }, [stopAudio]);

  const speak = useCallback(
    async (text: string) => {
      if (!text || !text.trim()) return;

      stopAudio();
      if (isMutedRef.current) return;

      const currentToken = speakTokenRef.current;
      setIsSpeaking(true);

      const audioUrl = await getGeminiTTS(text);
      if (currentToken !== speakTokenRef.current || isMutedRef.current) {
        if (audioUrl) URL.revokeObjectURL(audioUrl);
        setIsSpeaking(false);
        return;
      }

      if (audioUrl && audioRef.current) {
        const audio = audioRef.current;
        audio.src = audioUrl;
        audio.loop = false;
        audio.muted = isMutedRef.current;
        audio.onended = () => {
          setIsSpeaking(false);
          if (audioRef.current) {
            audioRef.current.src = '';
          }
          URL.revokeObjectURL(audioUrl);
        };
        audio.play().catch((err) => {
          console.error('Audio playback failed:', err);
          URL.revokeObjectURL(audioUrl);
          setIsSpeaking(false);
        });
      } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = 'es-ES';
        utterance.rate = 1.0;
        utterance.onend = () => setIsSpeaking(false);
        utterance.onerror = () => setIsSpeaking(false);
        window.speechSynthesis.speak(utterance);
      } else {
        setIsSpeaking(false);
      }
    },
    [stopAudio]
  );

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      if (audioRef.current) {
        audioRef.current.muted = next;
      }
      if (next) {
        stopAudio();
      }
      return next;
    });
  }, [stopAudio]);

  return {
    audioRef,
    isSpeaking,
    isMuted,
    speak,
    stopAudio,
    toggleMute,
  };
}
