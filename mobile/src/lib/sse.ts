// Server-sent events from POST /chat. Kept free of React Native imports so `node --test`
// can run its unit tests directly.

export type ChatEvent =
  | { type: 'status'; stage: string }
  | { type: 'text'; text: string }
  | { type: 'tool'; name: string; detail: string; ok: boolean }
  | {
      type: 'done';
      text: string;
      latency_ms: number;
      tokens: number;
      tool_calls: number;
      refused: boolean;
      model: string;
    }
  | { type: 'blocked'; score: number | null }
  | { type: 'error'; message: string };

/** Turns arbitrary network chunks into whole events. A chunk may end mid-event. */
export class SSEParser {
  private buffer = '';

  push(chunk: string): ChatEvent[] {
    this.buffer = (this.buffer + chunk).replace(/\r\n/g, '\n');
    const events: ChatEvent[] = [];
    let end = this.buffer.indexOf('\n\n');
    while (end !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const data = block
        .split('\n')
        .filter((line) => line.startsWith('data:'))
        .map((line) => line.slice(5).trimStart())
        .join('\n');
      if (data) {
        try {
          events.push(JSON.parse(data) as ChatEvent);
        } catch {
          // A malformed event is skipped rather than ending the whole answer.
        }
      }
      end = this.buffer.indexOf('\n\n');
    }
    return events;
  }
}
