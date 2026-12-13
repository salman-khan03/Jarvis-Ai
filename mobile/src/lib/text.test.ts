/// <reference types="node" />
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { boldSegments, newConversationId, recordingName, speakable } from './text.ts';

test('speakable strips markdown, code and links', () => {
  const text = 'The answer is **42**. See [docs](https://x.y).\n```py\nprint(1)\n```';
  assert.equal(speakable(text), 'The answer is 42. See docs. (code omitted)');
});

test('speakable cuts long text at a sentence boundary', () => {
  const text = `${'Sentence one is here. '.repeat(10)}tail`;
  const out = speakable(text, 100);
  assert.ok(out.length <= 100);
  assert.ok(out.endsWith('.'));
});

test('boldSegments splits bold spans', () => {
  assert.deepEqual(boldSegments('It is **42** now'), [
    { text: 'It is ', bold: false },
    { text: '42', bold: true },
    { text: ' now', bold: false },
  ]);
  assert.deepEqual(boldSegments('no bold'), [{ text: 'no bold', bold: false }]);
});

test('conversation ids match the API rule', () => {
  const id = newConversationId();
  assert.match(id, /^[A-Za-z0-9_-]{1,64}$/);
  assert.notEqual(id, newConversationId());
});

test('recordingName matches the browser recording format so Whisper can decode it', () => {
  assert.equal(recordingName('audio/webm;codecs=opus'), 'speech.webm');
  assert.equal(recordingName('audio/ogg'), 'speech.ogg');
  assert.equal(recordingName('audio/wav'), 'speech.wav');
  assert.equal(recordingName('audio/mp4'), 'speech.m4a');
  assert.equal(recordingName(''), 'speech.m4a');
});
