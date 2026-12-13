import { useCallback, useEffect, useState } from 'react';
import { RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, Label, Panel } from '../../components/Hud';
import { API_URL, api, type Metrics } from '../../lib/api';
import { useAuth, useSession } from '../../lib/auth';
import { colors, mono } from '../../theme';

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Panel style={styles.stat}>
      <Label>{label}</Label>
      <Text style={styles.value}>{value}</Text>
    </Panel>
  );
}

export default function Insights() {
  const session = useSession();
  const { handle, signOut } = useAuth();
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setMetrics(await api.metrics(session.token));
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

  const cost = metrics?.est_cost_usd;
  return (
    <SafeAreaView style={styles.screen} edges={['top']}>
      <ScrollView
        contentContainerStyle={{ padding: 16, gap: 12 }}
        refreshControl={<RefreshControl refreshing={loading} onRefresh={refresh} tintColor={colors.cyan} />}
      >
        <Text style={styles.title}>◈ INSIGHTS</Text>
        {error && <Text style={{ color: colors.danger }}>{error}</Text>}
        <View style={styles.grid}>
          <Stat label="MESSAGES" value={String(metrics?.messages ?? '–')} />
          <Stat label="CONVERSATIONS" value={String(metrics?.conversations ?? '–')} />
          <Stat
            label="AVG LATENCY"
            value={metrics?.avg_latency_ms != null ? `${(metrics.avg_latency_ms / 1000).toFixed(2)}s` : '–'}
          />
          <Stat label="TOKENS" value={metrics ? metrics.tokens.toLocaleString() : '–'} />
          <Stat label="TOOL CALLS" value={String(metrics?.tool_calls ?? '–')} />
          <Stat label="BLOCKED" value={String(metrics?.blocked ?? '–')} />
          <Stat label="EST. COST" value={cost != null ? `$${cost.toFixed(4)}` : '–'} />
        </View>
        <Text style={styles.hint}>
          Cost is estimated from published per-token prices; models without a published price are not counted.
        </Text>
        <Panel style={{ gap: 6 }}>
          <Label>SESSION</Label>
          <Text style={styles.text}>Signed in as {session.username}</Text>
          <Text style={styles.hint}>Server: {API_URL}</Text>
          <Button title="SIGN OUT" tone="danger" onPress={signOut} />
        </Panel>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  title: { color: colors.cyan, fontFamily: mono, fontSize: 18, letterSpacing: 3 },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  stat: { width: '47%' },
  value: { color: colors.text, fontSize: 22, fontFamily: mono },
  hint: { color: colors.muted, fontSize: 12 },
  text: { color: colors.text },
});
