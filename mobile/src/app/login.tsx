import { Redirect } from 'expo-router';
import { useState } from 'react';
import { KeyboardAvoidingView, Platform, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Core } from '../components/Core';
import { Button, Panel } from '../components/Hud';
import { API_URL } from '../lib/api';
import { useAuth } from '../lib/auth';
import { colors, mono } from '../theme';

export default function Login() {
  const { session, signIn, handle } = useAuth();
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (session) return <Redirect href="/chat" />;

  const submit = async () => {
    setError(null);
    if (mode === 'signup' && password !== confirm) {
      setError('Passwords do not match.');
      return;
    }
    setBusy(true);
    try {
      await signIn(mode, username.trim(), password);
    } catch (e) {
      setError(handle(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <SafeAreaView style={styles.screen}>
      <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : undefined} style={styles.center}>
        <Core size={140} busy={busy} />
        <Text style={styles.title}>J.A.R.V.I.S.</Text>
        <Text style={styles.subtitle}>Just A Rather Very Intelligent System</Text>
        <Panel style={styles.card}>
          <View style={styles.tabs}>
            {(['login', 'signup'] as const).map((m) => (
              <Text key={m} onPress={() => setMode(m)} style={[styles.tab, mode === m && styles.tabActive]}>
                {m === 'login' ? 'SIGN IN' : 'CREATE ACCOUNT'}
              </Text>
            ))}
          </View>
          <TextInput
            style={styles.input}
            placeholder="Username"
            placeholderTextColor={colors.muted}
            autoCapitalize="none"
            autoCorrect={false}
            value={username}
            onChangeText={setUsername}
            textContentType="username"
          />
          <TextInput
            style={styles.input}
            placeholder="Password"
            placeholderTextColor={colors.muted}
            secureTextEntry
            value={password}
            onChangeText={setPassword}
            textContentType={mode === 'login' ? 'password' : 'newPassword'}
          />
          {mode === 'signup' && (
            <TextInput
              style={styles.input}
              placeholder="Confirm password (10+ characters)"
              placeholderTextColor={colors.muted}
              secureTextEntry
              value={confirm}
              onChangeText={setConfirm}
              textContentType="newPassword"
            />
          )}
          {error && <Text style={styles.error}>{error}</Text>}
          <Button
            title={busy ? 'AUTHENTICATING…' : mode === 'login' ? 'AUTHENTICATE' : 'CREATE ACCOUNT'}
            onPress={submit}
            disabled={busy || !username || !password}
          />
        </Panel>
        <Text style={styles.server}>Server: {API_URL}</Text>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 20 },
  title: { color: colors.cyan, fontFamily: mono, fontSize: 28, letterSpacing: 6, marginTop: 18 },
  subtitle: { color: colors.muted, fontSize: 12, letterSpacing: 1, marginBottom: 20 },
  card: { width: '100%', maxWidth: 420, gap: 10 },
  tabs: { flexDirection: 'row', justifyContent: 'space-around', marginBottom: 4 },
  tab: { color: colors.muted, fontFamily: mono, fontSize: 12, letterSpacing: 1.5, paddingVertical: 6 },
  tabActive: { color: colors.cyan, borderBottomWidth: 2, borderBottomColor: colors.cyan },
  input: {
    borderWidth: 1,
    borderColor: colors.panelBorder,
    borderRadius: 8,
    color: colors.text,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
  },
  error: { color: colors.danger },
  server: { color: colors.muted, fontSize: 11, marginTop: 14, fontFamily: mono },
});
