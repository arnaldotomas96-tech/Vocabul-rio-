import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PRODUCTION = process.env.NODE_ENV === 'production';

// speechMetadata and speechConfig require v1beta on @google/genai >= 3.0.0
const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: 'v1beta',
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

type SpeechMode = 'word' | 'word_full' | 'sentence' | 'speech';
type VoiceChoice = 'female' | 'male';

const VOICE_MAP: Record<VoiceChoice, string> = {
  female: 'Kore',
  male: 'Charon',
};

const STYLE_MAP: Record<SpeechMode, string> = {
  word: 'Natural, warm, articulate Portuguese human teacher pronouncing a single word clearly without rushing',
  word_full:
    'Natural, warm, articulate Portuguese human teacher speaking calmly and expressively, reading the vocabulary word, pausing briefly before explaining its meaning, and pausing again before reading the example sentence',
  sentence:
    'Natural, warm, conversational Portuguese human speaker reading an example sentence with authentic expression and human cadence',
  speech:
    'Inspiring, warm, confident human Portuguese public speaker delivering a short 1-minute speech with natural breathing, emotion, and rhythmic pauses',
};

const MAX_CACHE_ENTRIES = 250;
const audioCache = new Map<string, Buffer>();

function getCachedAudio(key: string): Buffer | undefined {
  const hit = audioCache.get(key);
  if (hit) {
    // Refresh LRU order
    audioCache.delete(key);
    audioCache.set(key, hit);
  }
  return hit;
}

function setCachedAudio(key: string, buffer: Buffer): void {
  if (audioCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = audioCache.keys().next().value;
    if (oldestKey !== undefined) {
      audioCache.delete(oldestKey);
    }
  }
  audioCache.set(key, buffer);
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '16kb' }));

  app.post('/api/tts', async (req, res) => {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: 'Chave da API Gemini não configurada. Verifique Settings > Secrets.',
      });
      return;
    }

    const rawText = req.body?.text;
    const rawMode = req.body?.mode;
    const rawVoice = req.body?.voice;

    if (typeof rawText !== 'string') {
      res.status(400).json({ error: 'O texto para leitura é obrigatório.' });
      return;
    }

    const text = rawText.trim();
    if (text.length === 0 || text.length > 2500) {
      res.status(400).json({ error: 'O texto deve ter entre 1 e 2500 caracteres.' });
      return;
    }

    const mode: SpeechMode =
      rawMode === 'word' || rawMode === 'word_full' || rawMode === 'sentence' || rawMode === 'speech'
        ? rawMode
        : 'sentence';
    const voiceChoice: VoiceChoice = rawVoice === 'male' ? 'male' : 'female';
    const voiceName = VOICE_MAP[voiceChoice];
    const style = STYLE_MAP[mode];

    const cacheKey = `${voiceName}:${mode}:${text}`;
    const cached = getCachedAudio(cacheKey);
    if (cached) {
      res.setHeader('Content-Type', 'audio/wav');
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.send(cached);
      return;
    }

    try {
      const response = await ttsAi.models.generateContent({
        model: 'gemini-3.8-flash-lite-tts',
        contents: [
          {
            role: 'user',
            parts: [
              {
                text,
                speechMetadata: {
                  style,
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName },
            },
          },
        },
      });

      const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!base64Audio) {
        res.status(502).json({ error: 'Não foi possível gerar o áudio da voz humana.' });
        return;
      }

      const wavBuffer = Buffer.from(base64Audio, 'base64');
      setCachedAudio(cacheKey, wavBuffer);

      res.setHeader('Content-Type', 'audio/wav');
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.send(wavBuffer);
    } catch (error) {
      const errObj = error as { status?: number; message?: string };
      const status = typeof errObj?.status === 'number' && errObj.status >= 400 && errObj.status < 600
        ? errObj.status
        : 500;

      if (status === 401 || status === 403 || status === 400) {
        res.status(status).json({
          error: 'Verifique a chave da API Gemini em Settings > Secrets.',
        });
        return;
      }

      if (status === 429) {
        res.status(429).json({
          error: 'Limite temporário de áudio atingido. Tente novamente em alguns segundos.',
        });
        return;
      }

      res.status(500).json({
        error: 'Não foi possível reproduzir a voz natural no momento.',
      });
    }
  });

  if (IS_PRODUCTION) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
