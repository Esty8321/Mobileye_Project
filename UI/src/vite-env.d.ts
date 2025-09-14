/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE: string;
  // add more VITE_ variables here if you need them
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
