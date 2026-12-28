export interface Part {
  text: string;
  marked: boolean;
}

/** Cuts the text so that every given passage found in it can be highlighted. */
export function markPassages(text: string, passages: string[]): Part[] {
  const marked = new Array<boolean>(text.length).fill(false);
  for (const passage of passages) {
    if (!passage) continue;
    for (let i = text.indexOf(passage); i !== -1; i = text.indexOf(passage, i + 1)) {
      marked.fill(true, i, i + passage.length);
    }
  }
  const parts: Part[] = [];
  let start = 0;
  for (let i = 1; i <= text.length; i++) {
    if (i === text.length || marked[i] !== marked[start]) {
      parts.push({ text: text.slice(start, i), marked: marked[start]! });
      start = i;
    }
  }
  return parts;
}
