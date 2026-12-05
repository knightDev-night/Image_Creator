import { useState, type FormEvent } from "react";
import { apiKeyStore } from "../api/client";
import { useApp } from "../AppContext";
import { Button, Field, Modal } from "./ui";

export function ApiKeyDialog() {
  const { keyDialogOpen, setKeyDialogOpen, saveKey } = useApp();
  const [value, setValue] = useState(apiKeyStore.get());
  const [error, setError] = useState<string | null>(null);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const v = value.trim();
    if (!v.startsWith("ic_")) {
      setError("Image_Creator keys start with “ic_”. OpenAI/Anthropic keys will not work here.");
      return;
    }
    setError(null);
    saveKey(v);
  };

  return (
    <Modal open={keyDialogOpen} onClose={() => setKeyDialogOpen(false)} title="Connect to your Image_Creator backend">
      <form onSubmit={submit} className="stack">
        <p className="muted">
          Create a key on the machine running the backend, then paste it here. It is stored in this browser only.
        </p>
        <pre className="code">image-creator keys create --name browser</pre>
        <Field label="API key" error={error}>
          <input
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="ic_…"
          />
        </Field>
        <div className="row-end">
          {apiKeyStore.get() && (
            <Button
              variant="ghost"
              onClick={() => {
                setValue("");
                saveKey("");
              }}
            >
              Forget key
            </Button>
          )}
          <Button type="submit" variant="primary">
            Save key
          </Button>
        </div>
      </form>
    </Modal>
  );
}
