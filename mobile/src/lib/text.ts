// Text helpers shared by the chat screen. No React Native imports, so they are unit-tested.

/** Plain sentences for on-device speech: no Markdown, links reduced to their text. */
export function speakable(text: string, limit = 600): string {
  let out = text
    .replace(/```[\s\S]*?```/g, ' (code omitted) ')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[*_`#>|~]+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (out.length <= limit) return out;
  const cut = Math.max(
    out.lastIndexOf('. ', limit),
    out.lastIndexOf('? ', limit),
    out.lastIndexOf('! ', limit),
  );
  out = cut > limit / 3 ? out.slice(0, cut + 1) : `${out.slice(0, limit).trimEnd()}...`;
  return out;
}

export type Segment = { text: string; bold: boolean };

/** Splits **bold** spans so replies render without a Markdown library. */
export function boldSegments(text: string): Segment[] {
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter((p) => p !== '');
  return parts.map((p) =>
    p.startsWith('**') && p.endsWith('**') && p.length > 4
      ? { text: p.slice(2, -2), bold: true }
      : { text: p, bold: false },
  );
}

/** A random id for a new conversation, matching the API's [A-Za-z0-9_-]{1,64} rule. */
export function newConversationId(random: () => number = Math.random): string {
  const alphabet = 'abcdefghijklmnopqrstuvwxyz0123456789';
  let id = 'c_';
  for (let i = 0; i < 16; i += 1) id += alphabet[Math.floor(random() * alphabet.length)];
  return id;
}

/** Browsers record WebM (Chrome, Firefox) or MP4 (Safari); Whisper reads the format from the name. */
export function recordingName(mimeType: string): string {
  if (mimeType.includes('webm')) return 'speech.webm';
  if (mimeType.includes('ogg')) return 'speech.ogg';
  if (mimeType.includes('wav')) return 'speech.wav';
  return 'speech.m4a';
}
