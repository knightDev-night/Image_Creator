import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { consumeKeyFromUrl } from "./api/client";
import "./styles.css";

consumeKeyFromUrl();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
