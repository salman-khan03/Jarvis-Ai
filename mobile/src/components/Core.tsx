import { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, View } from 'react-native';

import { colors } from '../theme';

/** The rotating arc-reactor core from the website's HUD. Spins faster while `busy`. */
export function Core({ size = 120, busy = false }: { size?: number; busy?: boolean }) {
  const spin = useRef(new Animated.Value(0)).current;
  const pulse = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    spin.setValue(0);
    const loop = Animated.loop(
      Animated.timing(spin, {
        toValue: 1,
        duration: busy ? 1600 : 7000,
        easing: Easing.linear,
        useNativeDriver: true,
      }),
    );
    loop.start();
    return () => loop.stop();
  }, [busy, spin]);

  useEffect(() => {
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, { toValue: 1, duration: 1400, useNativeDriver: true }),
        Animated.timing(pulse, { toValue: 0, duration: 1400, useNativeDriver: true }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [pulse]);

  const rotate = spin.interpolate({ inputRange: [0, 1], outputRange: ['0deg', '360deg'] });
  const reverse = spin.interpolate({ inputRange: [0, 1], outputRange: ['360deg', '0deg'] });
  const glow = pulse.interpolate({ inputRange: [0, 1], outputRange: [0.55, 1] });
  const ring = (scale: number) => ({
    width: size * scale,
    height: size * scale,
    borderRadius: (size * scale) / 2,
  });

  return (
    <View style={[styles.wrap, { width: size, height: size }]} accessibilityLabel="JARVIS core">
      <Animated.View style={[styles.ring, styles.dashed, ring(1), { transform: [{ rotate }] }]} />
      <Animated.View style={[styles.ring, styles.arc, ring(0.78), { transform: [{ rotate: reverse }] }]} />
      <Animated.View style={[styles.ring, styles.dotted, ring(0.58), { transform: [{ rotate }] }]} />
      <Animated.View style={[styles.center, ring(0.32), { opacity: glow }]} />
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center', justifyContent: 'center' },
  ring: { position: 'absolute', borderColor: colors.cyan },
  dashed: { borderWidth: 2, borderStyle: 'dashed', opacity: 0.7 },
  arc: { borderWidth: 3, borderColor: 'transparent', borderTopColor: colors.cyan, borderRightColor: colors.cyanDim },
  dotted: { borderWidth: 1.5, borderStyle: 'dotted', opacity: 0.8 },
  center: {
    position: 'absolute',
    backgroundColor: colors.cyan,
    shadowColor: colors.cyan,
    shadowOpacity: 0.9,
    shadowRadius: 16,
    elevation: 12,
  },
});
