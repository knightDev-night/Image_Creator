import { useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppProvider } from "./AppContext";
import { ApiKeyDialog } from "./components/ApiKeyDialog";
import { Sidebar } from "./components/Sidebar";
import { CreateImagePage } from "./pages/CreateImagePage";
import { TrainingPage } from "./pages/TrainingPage";

export default function App() {
  const [navOpen, setNavOpen] = useState(false);
  return (
    <AppProvider>
      <BrowserRouter>
        <a className="skip-link" href="#main">
          Skip to content
        </a>
        <div className="app">
          <Sidebar open={navOpen} onNavigate={() => setNavOpen(false)} />
          <button
            type="button"
            className="nav-toggle btn btn-ghost btn-sm"
            aria-expanded={navOpen}
            aria-label={navOpen ? "Close menu" : "Open menu"}
            onClick={() => setNavOpen((v) => !v)}
          >
            ☰
          </button>
          <main id="main" className="main" tabIndex={-1}>
            <Routes>
              <Route path="/" element={<CreateImagePage />} />
              <Route path="/train" element={<TrainingPage />} />
              <Route path="*" element={<CreateImagePage />} />
            </Routes>
          </main>
        </div>
        <ApiKeyDialog />
      </BrowserRouter>
    </AppProvider>
  );
}
