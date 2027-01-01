import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const FAVICON_SVG =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">' +
  '<circle cx="32" cy="32" r="30" fill="#0b1117" stroke="#d9b563" stroke-width="4"/>' +
  '<polygon points="32,10 38,26 54,26 41,36 46,52 32,42 18,52 23,36 10,26 26,26" fill="none" stroke="#54c8a0" stroke-width="3" stroke-linejoin="round"/>' +
  '<circle cx="32" cy="32" r="5" fill="#d9b563"/>' +
  '</svg>';

const FAVICON_DATA_URI = `data:image/svg+xml,${encodeURIComponent(FAVICON_SVG)}`;

function elderSealFaviconPlugin(): Plugin {
  return {
    name: 'elder-seal-favicon',
    transformIndexHtml() {
      return [
        {
          tag: 'link',
          attrs: { rel: 'icon', type: 'image/svg+xml', href: FAVICON_DATA_URI },
          injectTo: 'head',
        },
      ];
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), elderSealFaviconPlugin()],
  base: './',
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (
            id.includes('/react/') ||
            id.includes('\\react\\') ||
            id.includes('/react-dom/') ||
            id.includes('\\react-dom\\') ||
            id.includes('/scheduler/') ||
            id.includes('\\scheduler\\')
          ) {
            return 'vendor-react';
          }
          if (
            id.includes('/peerjs/') ||
            id.includes('\\peerjs\\') ||
            id.includes('/webrtc-adapter/') ||
            id.includes('\\webrtc-adapter\\') ||
            id.includes('/js-binarypack/') ||
            id.includes('\\js-binarypack\\') ||
            id.includes('/eventemitter3/') ||
            id.includes('\\eventemitter3\\')
          ) {
            return 'vendor-peerjs';
          }
          if (id.includes('/lucide-react/') || id.includes('\\lucide-react\\')) {
            return 'vendor-icons';
          }
          return undefined;
        },
      },
    },
  },
});
