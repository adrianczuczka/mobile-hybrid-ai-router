/**
 * Root entry point for the Offline-First Mobile React Native app (iOS and Android).
 */
import React from "react";
import { useColorScheme } from "react-native";
import { StatusBar } from "expo-status-bar";
import { KeyboardProvider } from "react-native-keyboard-controller";
import { SafeAreaProvider } from "react-native-safe-area-context";
import { ChatScreen } from "./src/ui/ChatScreen";

export default function App(): React.JSX.Element {
  const colorScheme = useColorScheme();

  return (
    <SafeAreaProvider>
      <KeyboardProvider>
        <StatusBar style={colorScheme === "dark" ? "light" : "dark"} />
        <ChatScreen />
      </KeyboardProvider>
    </SafeAreaProvider>
  );
}
