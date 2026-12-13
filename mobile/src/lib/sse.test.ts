/// <reference types="node" />
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { SSEParser } from './sse.ts';

test('parses whole events', () => {
  const parser = new SSEParser();
  const events = parser.push('data: {"type":"text","text":"Hi"}\n\ndata: {"type":"status","stage":"guard"}\n\n');
  assert.deepEqual(events, [
    { type: 'text', text: 'Hi' },
    { type: 'status', stage: 'guard' },
  ]);
});

test('joins events split across chunks, including CRLF line ends', () => {
  const parser = new SSEParser();
  assert.deepEqual(parser.push('data: {"type":"text",'), []);
  assert.deepEqual(parser.push('"text":"a"}\r'), []);
  assert.deepEqual(parser.push('\n\r\ndata: {"type":"text","text":"b"}\n'), [{ type: 'text', text: 'a' }]);
  assert.deepEqual(parser.push('\n'), [{ type: 'text', text: 'b' }]);
});

test('skips malformed and comment-only blocks', () => {
  const parser = new SSEParser();
  const events = parser.push(': keep-alive\n\ndata: {oops\n\ndata: {"type":"blocked","score":0.99}\n\n');
  assert.deepEqual(events, [{ type: 'blocked', score: 0.99 }]);
});
