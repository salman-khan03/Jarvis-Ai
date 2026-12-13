import { Redirect } from 'expo-router';
import { Tabs } from 'expo-router/js-tabs';
import { Text, type TextStyle } from 'react-native';

import { useAuth } from '../../lib/auth';
import { colors, mono } from '../../theme';

function icon(glyph: string) {
  return ({ color }: { color: TextStyle['color'] }) => <Text style={{ color, fontSize: 18 }}>{glyph}</Text>;
}

export default function TabsLayout() {
  const { session, ready } = useAuth();
  if (ready && !session) return <Redirect href="/login" />;
  return (
    <Tabs
      screenOptions={{
        headerShown: false,
        tabBarStyle: { backgroundColor: colors.bg, borderTopColor: colors.panelBorder },
        tabBarActiveTintColor: colors.cyan,
        tabBarInactiveTintColor: colors.muted,
        tabBarLabelStyle: { fontFamily: mono, letterSpacing: 1 },
        sceneStyle: { backgroundColor: colors.bg },
      }}
    >
      <Tabs.Screen name="chat" options={{ title: 'Chat', tabBarIcon: icon('◉') }} />
      <Tabs.Screen name="docs" options={{ title: 'Docs', tabBarIcon: icon('▤') }} />
      <Tabs.Screen name="memory" options={{ title: 'Memory', tabBarIcon: icon('◇') }} />
      <Tabs.Screen name="insights" options={{ title: 'Insights', tabBarIcon: icon('◈') }} />
    </Tabs>
  );
}
