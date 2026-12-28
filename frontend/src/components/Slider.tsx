import { useEffect, useId, useState } from "react";

interface Props {
  label: string;
  help: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
}

/** A slider with a number box: the slider to explore, the box for an exact value. */
export function Slider({ label, help, value, min, max, step = 1, onChange }: Props) {
  const id = useId();
  // The box keeps what is being typed ("", "5") and only sends it when it is finished.
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);

  const commit = () => {
    const typed = Number(text);
    const valid = text.trim() !== "" && Number.isFinite(typed);
    const next = valid ? Math.min(max, Math.max(min, step < 1 ? typed : Math.round(typed))) : value;
    setText(String(next));
    if (next !== value) onChange(next);
  };

  return (
    <div className="field">
      <div className="field-head">
        <label htmlFor={id}>{label}</label>
        <input
          type="number"
          aria-label={`${label}, exact value`}
          min={min}
          max={max}
          step={step}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => e.key === "Enter" && commit()}
        />
      </div>
      <input
        id={id}
        type="range"
        aria-describedby={`${id}-help`}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <p id={`${id}-help`} className="muted">
        {help}
      </p>
    </div>
  );
}
