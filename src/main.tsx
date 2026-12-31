import { createRoot } from 'react-dom/client';
import './styles/index.css';
import { App } from './App';

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Root element #root not found');
}

// No StrictMode: its rehearsal unmount disposes the controller's live transport,
// which would drop an invited guest from the room they had just joined.
createRoot(rootEl).render(<App />);
