import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View, type ViewStyle } from 'react-native';

import { boldSegments } from '../lib/text';
import { colors, mono } from '../theme';

export function Panel({ children, style }: { children: ReactNode; style?: ViewStyle }) {
  return <View style={[styles.panel, style]}>{children}</View>;
}

export function Label({ children }: { children: ReactNode }) {
  return <Text style={styles.label}>{children}</Text>;
}

export function Button({
  title,
  onPress,
  disabled,
  tone = 'primary',
}: {
  title: string;
  onPress: () => void;
  disabled?: boolean;
  tone?: 'primary' | 'ghost' | 'danger';
}) {
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.button,
        tone === 'ghost' && styles.ghost,
        tone === 'danger' && styles.danger,
        (pressed || disabled) && { opacity: 0.6 },
      ]}
    >
      <Text style={[styles.buttonText, tone !== 'primary' && { color: tone === 'danger' ? colors.danger : colors.cyan }]}>
        {title}
      </Text>
    </Pressable>
  );
}

/** Renders reply text with **bold** spans; everything else is plain text, never HTML. */
export function RichText({ text, style }: { text: string; style?: object }) {
  return (
    <Text style={[styles.body, style]} selectable>
      {boldSegments(text).map((segment, i) => (
        <Text key={i} style={segment.bold ? styles.bold : undefined}>
          {segment.text}
        </Text>
      ))}
    </Text>
  );
}

export type Step = { name: string; detail: string; ok: boolean; alert?: boolean };

const ICONS: Record<string, string> = {
  guard: '⛨',
  search_documents: '▤',
  web_search: '⌕',
  get_weather: '☁',
  calculate: '∑',
  get_current_time: '◷',
  remember: '✚',
  recall: '↺',
  forget: '✕',
  voice: '♪',
};

export function Activity({ steps }: { steps: Step[] }) {
  if (steps.length === 0) return null;
  return (
    <Panel style={{ marginHorizontal: 12, marginBottom: 6, paddingVertical: 6 }}>
      <Label>AGENT ACTIVITY</Label>
      {steps.slice(-5).map((step, i) => (
        <Text
          key={i}
          numberOfLines={1}
          style={[styles.step, step.alert ? { color: colors.amber } : !step.ok && { color: colors.danger }]}
        >
          {ICONS[step.name] ?? '◆'} {step.name} <Text style={{ color: colors.muted }}>{step.detail}</Text>
        </Text>
      ))}
    </Panel>
  );
}

const styles = StyleSheet.create({
  panel: {
    backgroundColor: colors.panel,
    borderColor: colors.panelBorder,
    borderWidth: 1,
    borderRadius: 10,
    padding: 12,
  },
  label: { color: colors.cyanDim, fontFamily: mono, fontSize: 11, letterSpacing: 2, marginBottom: 4 },
  button: {
    backgroundColor: colors.cyan,
    borderRadius: 8,
    paddingVertical: 12,
    paddingHorizontal: 16,
    alignItems: 'center',
  },
  ghost: { backgroundColor: 'transparent', borderWidth: 1, borderColor: colors.panelBorder },
  danger: { backgroundColor: 'transparent', borderWidth: 1, borderColor: colors.danger },
  buttonText: { color: colors.bg, fontWeight: '700', letterSpacing: 1.5, fontFamily: mono },
  body: { color: colors.text, fontSize: 15, lineHeight: 22 },
  bold: { fontWeight: '700', color: '#ffffff' },
  step: { color: colors.text, fontFamily: mono, fontSize: 12, paddingVertical: 1 },
});
