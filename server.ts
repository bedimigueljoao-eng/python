import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import express, { type Request, type Response } from 'express';

const PORT = Number(process.env.PORT || 3000);
const PYTHON_HOST = '127.0.0.1';
const PYTHON_PORT = Number(process.env.PYTHON_ENGINE_PORT || 8001);
const PYTHON_BASE_URL = `http://${PYTHON_HOST}:${PYTHON_PORT}`;

let pythonProc: ChildProcess | null = null;
let pythonReadyPromise: Promise<void> | null = null;

function startPythonEngine(): Promise<void> {
  if (pythonReadyPromise) return pythonReadyPromise;

  pythonReadyPromise = new Promise((resolve) => {
    const proc = spawn(
      'python3',
      [
        '-m',
        'uvicorn',
        'prediction_engine.api:app',
        '--host',
        PYTHON_HOST,
        '--port',
        String(PYTHON_PORT),
        '--log-level',
        'warning',
      ],
      {
        cwd: process.cwd(),
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );

    pythonProc = proc;

    proc.stdout?.on('data', (chunk) => {
      process.stdout.write(`[python-engine] ${chunk}`);
    });
    proc.stderr?.on('data', (chunk) => {
      process.stderr.write(`[python-engine] ${chunk}`);
    });
    proc.on('exit', (code) => {
      console.error(`[python-engine] exited with code ${code}`);
      pythonProc = null;
      pythonReadyPromise = null;
    });

    const deadline = Date.now() + 20000;
    const pollHealth = async () => {
      while (Date.now() < deadline) {
        try {
          const resp = await fetch(`${PYTHON_BASE_URL}/api/health`);
          if (resp.ok) {
            resolve();
            return;
          }
        } catch {
          // Still starting
        }
        await new Promise((r) => setTimeout(r, 250));
      }
      resolve();
    };
    void pollHealth();
  });

  return pythonReadyPromise;
}

function shutdownPython(): void {
  if (pythonProc && !pythonProc.killed) {
    pythonProc.kill('SIGTERM');
    pythonProc = null;
  }
}

process.on('SIGINT', () => {
  shutdownPython();
  process.exit(0);
});
process.on('SIGTERM', () => {
  shutdownPython();
  process.exit(0);
});
process.on('exit', shutdownPython);

async function bootstrap() {
  void startPythonEngine();

  const app = express();
  app.use(express.json({ limit: '4mb' }));

  app.get('/api/download/standalone-python', (_req: Request, res: Response) => {
    const filePath = path.resolve(process.cwd(), 'standalone_python', 'bacbo_motor.py');
    if (!fs.existsSync(filePath)) {
      res.status(404).json({ detail: 'Ficheiro standalone não encontrado.' });
      return;
    }
    res.download(filePath, 'bacbo_motor.py');
  });

  // Proxy all /api/* requests to the Python FastAPI engine
  app.use('/api', async (req: Request, res: Response) => {
    try {
      await startPythonEngine();
      const targetUrl = `${PYTHON_BASE_URL}/api${req.url}`;
      const method = req.method.toUpperCase();
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };

      const fetchOptions: RequestInit = {
        method,
        headers,
      };
      if (method !== 'GET' && method !== 'HEAD' && req.body !== undefined) {
        fetchOptions.body = JSON.stringify(req.body);
      }

      const upstream = await fetch(targetUrl, fetchOptions);
      const text = await upstream.text();
      const contentType = upstream.headers.get('content-type') || 'application/json';
      res.status(upstream.status).setHeader('Content-Type', contentType).send(text);
    } catch (err) {
      console.error('Python engine proxy error:', err);
      res.status(503).json({
        detail: 'Motor Python em inicialização ou indisponível. Tenta novamente em instantes.',
      });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build not found');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Bac Bo Intelligent Prediction Server running on http://0.0.0.0:${PORT}`);
  });
}

void bootstrap();
