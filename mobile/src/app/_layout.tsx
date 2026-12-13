import { Stack } from 'expo-router/stack';
import { StatusBar } from 'expo-status-bar';

import { AuthProvider } from '../lib/auth';
import { colors } from '../theme';

export default function RootLayout() {
  return (
    <AuthProvider>
      <StatusBar style="light" />
      <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: colors.bg } }} />
    </AuthProvider>
  );
}
