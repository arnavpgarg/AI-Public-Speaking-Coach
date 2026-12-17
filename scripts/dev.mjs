import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = fileURLToPath(new URL('../', import.meta.url));
const viteEntry = join(projectRoot, 'node_modules', 'vite', 'bin', 'vite.js');
const venvDirs = ['.venv', 'myenv', 'venv'];
const localPython = venvDirs
  .map((dir) =>
    join(
      projectRoot,
      dir,
      process.platform === 'win32' ? 'Scripts' : 'bin',
      process.platform === 'win32' ? 'python.exe' : 'python'
    )
  )
  .find((candidate) => existsSync(candidate));
const pythonCommand = process.env.PYTHON || localPython || 'python';

if (!existsSync(viteEntry)) {
  console.error('Frontend dependencies are missing. Run npm install first.');
  process.exit(1);
}

const processes = [
  spawn(process.execPath, [viteEntry, '--host', '0.0.0.0', '--open'], {
    cwd: projectRoot,
    stdio: 'inherit',
    env: process.env
  }),
  spawn(pythonCommand, [join(projectRoot, 'backend_server.py')], {
    cwd: projectRoot,
    stdio: 'inherit',
    env: process.env
  })
];

let stopping = false;

function stopAll(exitCode = 0) {
  if (stopping) return;
  stopping = true;
  for (const child of processes) {
    if (child.exitCode === null) child.kill();
  }
  process.exitCode = exitCode;
}

for (const child of processes) {
  child.on('error', (error) => {
    console.error(`Unable to start a development process: ${error.message}`);
    stopAll(1);
  });
  child.on('exit', (code, signal) => {
    if (!stopping) {
      if (signal) console.log(`Development process stopped (${signal}).`);
      stopAll(code ?? 1);
    }
  });
}

process.on('SIGINT', () => stopAll(0));
process.on('SIGTERM', () => stopAll(0));
