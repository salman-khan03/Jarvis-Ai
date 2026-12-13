import { useCallback, useEffect, useState } from 'react';
import { FlatList, RefreshControl, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, Label, Panel } from '../../components/Hud';
import { api, type Note } from '../../lib/api';
import { useAuth, useSession } from '../../lib/auth';
import { colors, mono } from '../../theme';

export default function Memory() {
  const session = useSession();
  const { handle } = useAuth();
  const [notes, setNotes] = useState<Note[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setNotes(await api.notes(session.token));
      setError(null);
    } catch (e) {
      setError(handle(e));
    } finally {
      setLoading(false);
    }
  }, [handle, session.token]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const forget = async (note: Note) => {
    try {
      await api.deleteNote(session.token, note.id);
      await refresh();
    } catch (e) {
      setError(handle(e));
    }
  };

  return (
    <SafeAreaView style={styles.screen} edges={['top']}>
      <Text style={styles.title}>◇ LONG-TERM MEMORY</Text>
      <Text style={styles.hint}>Facts JARVIS remembered for you. Say "remember that…" in chat to add one.</Text>
      {error && <Text style={[styles.hint, { color: colors.danger }]}>{error}</Text>}
      <FlatList
        data={notes}
        keyExtractor={(n) => n.id}
        contentContainerStyle={{ padding: 16, gap: 10 }}
        refreshControl={<RefreshControl refreshing={loading} onRefresh={refresh} tintColor={colors.cyan} />}
        ListEmptyComponent={<Text style={styles.hint}>Nothing remembered yet.</Text>}
        renderItem={({ item }) => (
          <Panel style={styles.row}>
            <View style={{ flex: 1 }}>
              <Text style={styles.text}>{item.text}</Text>
              <Label>{item.created_at.replace('T', ' ').slice(0, 16)}</Label>
            </View>
            <Button title="FORGET" tone="ghost" onPress={() => forget(item)} />
          </Panel>
        )}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  title: { color: colors.cyan, fontFamily: mono, fontSize: 18, letterSpacing: 3, padding: 16, paddingBottom: 4 },
  hint: { color: colors.muted, fontSize: 13, paddingHorizontal: 16 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  text: { color: colors.text, fontSize: 15, marginBottom: 2 },
});
