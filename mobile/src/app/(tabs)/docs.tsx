import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useState } from 'react';
import { FlatList, RefreshControl, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, Label, Panel } from '../../components/Hud';
import { api, type DocumentInfo } from '../../lib/api';
import { confirmDestructive } from '../../lib/confirm';
import { useAuth, useSession } from '../../lib/auth';
import { colors, mono } from '../../theme';

const TYPES = ['application/pdf', 'text/plain', 'text/markdown', 'text/x-markdown'];

export default function Docs() {
  const session = useSession();
  const { handle } = useAuth();
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setDocs(await api.documents(session.token));
    } catch (e) {
      setStatus(handle(e));
    } finally {
      setLoading(false);
    }
  }, [handle, session.token]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const upload = async () => {
    const picked = await DocumentPicker.getDocumentAsync({ type: TYPES, copyToCacheDirectory: true });
    if (picked.canceled) return;
    const file = picked.assets[0];
    setStatus(`Indexing ${file.name}…`);
    try {
      const result = await api.uploadDocument(session.token, {
        uri: file.uri,
        name: file.name,
        type: file.mimeType ?? 'application/octet-stream',
      });
      setStatus(`Indexed ${result.filename}: ${result.pages} page(s), ${result.chunks} chunk(s).`);
      await refresh();
    } catch (e) {
      setStatus(handle(e));
    }
  };

  const remove = (doc: DocumentInfo) =>
    confirmDestructive('Delete document?', `${doc.filename} will be removed from your knowledge base.`, 'Delete', () => {
      void (async () => {
        try {
          await api.deleteDocument(session.token, doc.id);
          await refresh();
        } catch (e) {
          setStatus(handle(e));
        }
      })();
    });

  return (
    <SafeAreaView style={styles.screen} edges={['top']}>
      <Text style={styles.title}>▤ KNOWLEDGE BASE</Text>
      <Text style={styles.hint}>PDF, TXT or Markdown, up to 10 MB. JARVIS cites them as (file, page).</Text>
      <View style={{ paddingHorizontal: 16, gap: 8 }}>
        <Button title="UPLOAD DOCUMENT" onPress={upload} />
        {status && <Text style={styles.status}>{status}</Text>}
      </View>
      <FlatList
        data={docs}
        keyExtractor={(d) => String(d.id)}
        contentContainerStyle={{ padding: 16, gap: 10 }}
        refreshControl={<RefreshControl refreshing={loading} onRefresh={refresh} tintColor={colors.cyan} />}
        ListEmptyComponent={<Text style={styles.hint}>No documents yet.</Text>}
        renderItem={({ item }) => (
          <Panel style={styles.row}>
            <View style={{ flex: 1 }}>
              <Text style={styles.name}>{item.filename}</Text>
              <Label>
                {item.pages} PAGE(S) · {item.chunks} CHUNK(S)
              </Label>
            </View>
            <Button title="DELETE" tone="danger" onPress={() => remove(item)} />
          </Panel>
        )}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  title: { color: colors.cyan, fontFamily: mono, fontSize: 18, letterSpacing: 3, padding: 16, paddingBottom: 4 },
  hint: { color: colors.muted, fontSize: 13, paddingHorizontal: 16, marginBottom: 10 },
  status: { color: colors.text, fontSize: 13 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  name: { color: colors.text, fontSize: 15, marginBottom: 2 },
});
