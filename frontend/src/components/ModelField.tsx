import { useId } from "react";
import type { ModelRef } from "../api/types";
import type { Role } from "../domain/providers";
import { defaultModel, PROVIDERS, providerIdOf, providersFor } from "../domain/providers";

interface Props {
  label: string;
  help: string;
  role: Role;
  value: ModelRef;
  onChange: (value: ModelRef) => void;
}

const TYPE_A_NAME = "";

export function ModelField({ label, help, role, value, onChange }: Props) {
  const id = useId();
  const providerId = providerIdOf(value, role);
  const provider = PROVIDERS.find((p) => p.id === providerId);
  const models = provider?.offers[role]?.models ?? [];
  const known = models.includes(value.model);

  return (
    <fieldset className="field">
      <legend>{label}</legend>
      <p className="muted">{help}</p>
      <div className="row">
        <label htmlFor={`${id}-provider`}>
          Provider
          <select
            id={`${id}-provider`}
            value={providerId}
            onChange={(e) => onChange(defaultModel(e.target.value, role))}
          >
            <option value="mock">Mock (no key, for trying)</option>
            {providersFor(role).map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="other">Other, OpenAI compatible</option>
          </select>
        </label>
        {provider && (
          <label htmlFor={`${id}-model`}>
            Model
            <select
              id={`${id}-model`}
              value={known ? value.model : TYPE_A_NAME}
              onChange={(e) => onChange({ ...value, model: e.target.value })}
            >
              {models.map((m) => (
                <option key={m}>{m}</option>
              ))}
              <option value={TYPE_A_NAME}>Another model…</option>
            </select>
          </label>
        )}
        {providerId !== "mock" && !known && (
          <label htmlFor={`${id}-name`}>
            Model name
            <input
              id={`${id}-name`}
              value={value.model}
              onChange={(e) => onChange({ ...value, model: e.target.value })}
            />
          </label>
        )}
        {providerId === "other" && (
          <label htmlFor={`${id}-url`}>
            Address
            <input
              id={`${id}-url`}
              type="url"
              placeholder="http://localhost:11434/v1"
              value={value.base_url ?? ""}
              onChange={(e) => onChange({ ...value, base_url: e.target.value })}
            />
          </label>
        )}
        {providerId !== "mock" && (
          <label htmlFor={`${id}-pace`}>
            Requests per minute (empty: no limit)
            <input
              id={`${id}-pace`}
              type="number"
              min={1}
              step={1}
              value={value.requests_per_minute ?? ""}
              onChange={(e) => {
                const pace = Math.floor(Number(e.target.value));
                onChange({ ...value, requests_per_minute: pace > 0 ? pace : undefined });
              }}
            />
          </label>
        )}
      </div>
      {provider && (
        <p className="muted">
          <a href={provider.keyUrl} target="_blank" rel="noreferrer">
            Get a key
          </a>
          , put it in the .env file as <code>{provider.key}</code>, then restart the backend.{" "}
          {provider.note}
        </p>
      )}
    </fieldset>
  );
}
