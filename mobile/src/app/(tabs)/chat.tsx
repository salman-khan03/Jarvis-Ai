import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';
import * as Speech from 'expo-speech';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  FlatList,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Core } from '../../components/Core';
import { Activity, Button, Panel, RichText, type Step } from '../../components/Hud';
import { api, type Model, streamChat } from '../../lib/api';
import { useAuth, useSession } from '../../lib/auth';
import type { ChatEvent } from '../../lib/sse';
import { newConversationId, speakable } from '../../lib/text';
import { colors, mono } from '../../theme';

type Message = { id: string; role: 'user' | 'assistant'; text: string; meta?: string; tone?: 'alert' | 'error' };

let counter = 0;
const nextId = () => `m${(counter += 1)}`;

export default function Chat() {
  const session = useSession();
  const { handle } = useAuth();
  const [messages, setMessages] = useState<Message[]>([]);
  const [steps, setSteps] = useState<Step[]>([]);
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [voiceOn, setVoiceOn] = useState(true);
  const [models, setModels] = useState<Model[]>([]);
  const [model, setModel] = useState<Model | null>(null);
  const [picking, setPicking] = useState(false);
  const [filter, setFilter] = useState('');
  const conversation = useRef(newConversationId());
  const list = useRef<FlatList<Message>>(null);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const recording = useAudioRecorderState(recorder);

  useEffect(() => {
    api
      .models(session.token)
      .then((found) => {
        setModels(found);
        setModel(found.find((m) => m.default) ?? found[0] ?? null);
      })
      .catch(handle);
  }, [session.token, handle]);

  const patchLast = (change: (m: Message) => Message) =>
    setMessages((all) => [...all.slice(0, -1), change(all[all.length - 1])]);

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || busy) return;
      setDraft('');
      setBusy(true);
      setSteps([{ name: 'guard', detail: 'Screening message for prompt injection', ok: true }]);
      setMessages((all) => [
        ...all,
        { id: nextId(), role: 'user', text: message },
        { id: nextId(), role: 'assistant', text: '' },
      ]);
      await Speech.stop();

      const onEvent = (event: ChatEvent) => {
        switch (event.type) {
          case 'text':
            patchLast((m) => ({ ...m, text: m.text + event.text }));
            break;
          case 'tool':
            setSteps((s) => [...s, { name: event.name, detail: event.detail, ok: event.ok }]);
            break;
          case 'done': {
            const reply = event.refused ? "I can't help with that one. Try rephrasing it." : event.text;
            const meta = `⏱ ${(event.latency_ms / 1000).toFixed(1)}s · ${event.tokens} tokens · ${event.tool_calls} tool call(s)`;
            patchLast((m) => ({ ...m, text: reply || m.text || '(no answer)', meta }));
            if (voiceOn && reply && !event.refused) Speech.speak(speakable(reply), { rate: 1.0, pitch: 0.95 });
            break;
          }
          case 'blocked':
            setSteps((s) => [...s, { name: 'guard', detail: 'Blocked: likely prompt injection', ok: false, alert: true }]);
            patchLast((m) => ({
              ...m,
              tone: 'alert',
              text: `Security protocol: that message looks like a prompt-injection attempt (risk ${(event.score ?? 1).toFixed(2)}), so I did not act on it.`,
            }));
            break;
          case 'error':
            patchLast((m) => ({ ...m, tone: 'error', text: event.message }));
            break;
          case 'status':
            break;
        }
      };

      try {
        await streamChat(
          session.token,
          { message, conversation_id: conversation.current, model: model?.key },
          onEvent,
        );
      } catch (error) {
        patchLast((m) => ({ ...m, tone: 'error', text: handle(error) }));
      } finally {
        setBusy(false);
      }
    },
    [busy, handle, model, session.token, voiceOn],
  );

  const toggleRecording = async () => {
    try {
      if (recording.isRecording) {
        await recorder.stop();
        await setAudioModeAsync({ allowsRecording: false });
        const uri = recorder.uri;
        if (!uri) return;
        setSteps([{ name: 'voice', detail: 'Transcribing with Whisper', ok: true }]);
        const { text } = await api.transcribe(session.token, uri);
        if (text) await send(text);
        return;
      }
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        setSteps([{ name: 'voice', detail: 'Microphone permission was denied', ok: false }]);
        return;
      }
      await Speech.stop();
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
    } catch (error) {
      setSteps([{ name: 'voice', detail: handle(error), ok: false }]);
    }
  };

  const newConversation = async () => {
    await Speech.stop();
    const old = conversation.current;
    conversation.current = newConversationId();
    setMessages([]);
    setSteps([]);
    api.clearChat(session.token, old).catch(() => undefined);
  };

  const shown = models.filter((m) => m.label.toLowerCase().includes(filter.toLowerCase()));

  return (
    <SafeAreaView style={styles.screen} edges={['top']}>
      <View style={styles.header}>
        <Core size={44} busy={busy || recording.isRecording} />
        <View style={{ flex: 1 }}>
          <Text style={styles.brand}>JARVIS</Text>
          <Pressable onPress={() => setPicking(true)} accessibilityRole="button">
            <Text style={styles.model} numberOfLines={1}>
              ◈ {model?.label ?? 'default model'} ▾
            </Text>
          </Pressable>
        </View>
        <View style={styles.voice}>
          <Text style={styles.small}>VOICE</Text>
          <Switch value={voiceOn} onValueChange={setVoiceOn} trackColor={{ true: colors.cyanDim }} />
        </View>
        <Pressable onPress={newConversation} accessibilityRole="button" style={styles.newButton}>
          <Text style={styles.newText}>＋</Text>
        </Pressable>
      </View>

      <KeyboardAvoidingView
        style={{ flex: 1 }}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        keyboardVerticalOffset={Platform.OS === 'ios' ? 90 : 0}
      >
        <FlatList
          ref={list}
          data={messages}
          keyExtractor={(m) => m.id}
          contentContainerStyle={styles.list}
          onContentSizeChange={() => list.current?.scrollToEnd({ animated: true })}
          ListEmptyComponent={
            <View style={styles.empty}>
              <Core size={150} />
              <Text style={styles.greeting}>At your service, {session.username}.</Text>
              <Text style={styles.hint}>Ask about your documents, the web, the weather, or say it with the mic.</Text>
            </View>
          }
          renderItem={({ item }) => (
            <View style={[styles.bubble, item.role === 'user' ? styles.user : styles.assistant]}>
              {item.text ? (
                <RichText
                  text={item.text}
                  style={item.tone === 'alert' ? { color: colors.amber } : item.tone === 'error' ? { color: colors.danger } : undefined}
                />
              ) : (
                <Text style={styles.thinking}>▍ processing…</Text>
              )}
              {item.meta && <Text style={styles.meta}>{item.meta}</Text>}
            </View>
          )}
        />
        <Activity steps={steps} />
        <View style={styles.inputRow}>
          <Pressable
            onPress={toggleRecording}
            disabled={busy}
            accessibilityRole="button"
            accessibilityLabel={recording.isRecording ? 'Stop recording' : 'Record a message'}
            style={[styles.mic, recording.isRecording && styles.micOn]}
          >
            <Text style={[styles.micText, recording.isRecording && { color: colors.bg }]}>
              {recording.isRecording ? '■' : '🎙'}
            </Text>
          </Pressable>
          <TextInput
            style={styles.input}
            placeholder="Message JARVIS…"
            placeholderTextColor={colors.muted}
            value={draft}
            onChangeText={setDraft}
            onSubmitEditing={() => send(draft)}
            editable={!busy}
            multiline
            maxLength={8000}
          />
          <Pressable
            onPress={() => send(draft)}
            disabled={busy || !draft.trim()}
            accessibilityRole="button"
            style={[styles.send, (busy || !draft.trim()) && { opacity: 0.4 }]}
          >
            <Text style={styles.sendText}>➤</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>

      <Modal visible={picking} animationType="slide" transparent onRequestClose={() => setPicking(false)}>
        <View style={styles.modalBackdrop}>
          <Panel style={styles.modal}>
            <Text style={styles.brand}>SELECT MODEL</Text>
            <Text style={styles.hint}>
              Groq models are free and fast. OpenRouter adds many more; free ones are rate-limited.
            </Text>
            <TextInput
              style={styles.search}
              placeholder="Search models"
              placeholderTextColor={colors.muted}
              value={filter}
              onChangeText={setFilter}
              autoCapitalize="none"
            />
            <FlatList
              data={shown}
              keyExtractor={(m) => m.key}
              style={{ maxHeight: 380 }}
              renderItem={({ item }) => (
                <Pressable
                  onPress={() => {
                    setModel(item);
                    setPicking(false);
                  }}
                  style={[styles.option, model?.key === item.key && styles.optionOn]}
                >
                  <Text style={styles.optionText}>{item.label}</Text>
                  <Text style={styles.small}>
                    {item.free ? 'FREE' : 'PAID'}
                    {item.context_length ? ` · ${Math.round(item.context_length / 1000)}k ctx` : ''}
                    {item.default ? ' · DEFAULT' : ''}
                  </Text>
                </Pressable>
              )}
            />
            <Button title="CLOSE" tone="ghost" onPress={() => setPicking(false)} />
          </Panel>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: colors.panelBorder,
  },
  brand: { color: colors.cyan, fontFamily: mono, fontSize: 16, letterSpacing: 4 },
  model: { color: colors.muted, fontSize: 12, fontFamily: mono },
  voice: { alignItems: 'center' },
  small: { color: colors.muted, fontSize: 10, fontFamily: mono, letterSpacing: 1 },
  newButton: { borderWidth: 1, borderColor: colors.panelBorder, borderRadius: 8, paddingHorizontal: 10, paddingVertical: 4 },
  newText: { color: colors.cyan, fontSize: 20 },
  list: { padding: 12, gap: 10, flexGrow: 1 },
  empty: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, paddingTop: 40 },
  greeting: { color: colors.text, fontSize: 18, marginTop: 12 },
  hint: { color: colors.muted, fontSize: 13, textAlign: 'center', marginBottom: 6 },
  bubble: { borderRadius: 12, padding: 12, maxWidth: '88%', borderWidth: 1 },
  user: { alignSelf: 'flex-end', backgroundColor: 'rgba(0,229,255,0.12)', borderColor: colors.panelBorder },
  assistant: { alignSelf: 'flex-start', backgroundColor: colors.panel, borderColor: 'rgba(0,229,255,0.15)' },
  thinking: { color: colors.cyanDim, fontFamily: mono },
  meta: { color: colors.muted, fontSize: 11, marginTop: 6, fontFamily: mono },
  inputRow: {
    flexDirection: 'row',
    alignItems: 'flex-end',
    gap: 8,
    padding: 10,
    borderTopWidth: 1,
    borderTopColor: colors.panelBorder,
  },
  mic: {
    width: 44,
    height: 44,
    borderRadius: 22,
    borderWidth: 1,
    borderColor: colors.cyan,
    alignItems: 'center',
    justifyContent: 'center',
  },
  micOn: { backgroundColor: colors.danger, borderColor: colors.danger },
  micText: { fontSize: 18, color: colors.cyan },
  input: {
    flex: 1,
    maxHeight: 120,
    borderWidth: 1,
    borderColor: colors.panelBorder,
    borderRadius: 10,
    color: colors.text,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
  },
  send: { width: 44, height: 44, borderRadius: 22, backgroundColor: colors.cyan, alignItems: 'center', justifyContent: 'center' },
  sendText: { color: colors.bg, fontSize: 18 },
  modalBackdrop: { flex: 1, backgroundColor: 'rgba(0,0,0,0.7)', justifyContent: 'flex-end' },
  modal: { backgroundColor: colors.bg, gap: 10, borderBottomLeftRadius: 0, borderBottomRightRadius: 0, paddingBottom: 30 },
  search: {
    borderWidth: 1,
    borderColor: colors.panelBorder,
    borderRadius: 8,
    color: colors.text,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  option: { paddingVertical: 10, paddingHorizontal: 8, borderRadius: 8 },
  optionOn: { backgroundColor: 'rgba(0,229,255,0.12)' },
  optionText: { color: colors.text, fontSize: 14 },
});
