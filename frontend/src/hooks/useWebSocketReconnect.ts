/**
 * WebSocket reconnection hook with exponential backoff.
 * Automatically reconnects on disconnect with configurable retry logic.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

interface UseWebSocketReconnectOptions {
  url: string;
  maxRetries?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  onMessage?: (data: unknown) => void;
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (error: Event) => void;
}

interface WebSocketReconnectState {
  isConnected: boolean;
  retryCount: number;
  lastError: string | null;
}

export function useWebSocketReconnect({
  url,
  maxRetries = 10,
  baseDelayMs = 1000,
  maxDelayMs = 30000,
  onMessage,
  onOpen,
  onClose,
  onError,
}: UseWebSocketReconnectOptions) {
  const wsRef = useRef<WebSocket | null>(null);
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout>>();
  const retryCountRef = useRef(0);
  const isMountedRef = useRef(true);

  const [state, setState] = useState<WebSocketReconnectState>({
    isConnected: false,
    retryCount: 0,
    lastError: null,
  });

  const getBackoffDelay = useCallback(
    (attempt: number): number => {
      // Exponential backoff with jitter: delay = min(base * 2^attempt + jitter, max)
      const exponential = baseDelayMs * Math.pow(2, attempt);
      const jitter = Math.random() * baseDelayMs;
      return Math.min(exponential + jitter, maxDelayMs);
    },
    [baseDelayMs, maxDelayMs]
  );

  const connect = useCallback(() => {
    if (!isMountedRef.current) return;

    // Clean up existing connection
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    try {
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        retryCountRef.current = 0;
        setState({ isConnected: true, retryCount: 0, lastError: null });
        onOpen?.();
      };

      ws.onmessage = (event: MessageEvent) => {
        try {
          const data = JSON.parse(event.data);
          onMessage?.(data);
        } catch {
          onMessage?.(event.data);
        }
      };

      ws.onclose = () => {
        setState((prev) => ({ ...prev, isConnected: false }));
        onClose?.();

        // Attempt reconnection
        if (isMountedRef.current && retryCountRef.current < maxRetries) {
          const delay = getBackoffDelay(retryCountRef.current);
          retryCountRef.current += 1;
          setState((prev) => ({
            ...prev,
            retryCount: retryCountRef.current,
            lastError: `Reconnecting in ${Math.round(delay / 1000)}s...`,
          }));
          retryTimeoutRef.current = setTimeout(connect, delay);
        }
      };

      ws.onerror = (error: Event) => {
        setState((prev) => ({ ...prev, lastError: 'WebSocket error' }));
        onError?.(error);
      };
    } catch (err) {
      setState((prev) => ({
        ...prev,
        lastError: `Connection failed: ${err}`,
      }));
    }
  }, [url, maxRetries, getBackoffDelay, onMessage, onOpen, onClose, onError]);

  const disconnect = useCallback(() => {
    if (retryTimeoutRef.current) {
      clearTimeout(retryTimeoutRef.current);
    }
    retryCountRef.current = maxRetries; // Prevent reconnection
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setState({ isConnected: false, retryCount: 0, lastError: null });
  }, [maxRetries]);

  const send = useCallback((data: unknown) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(typeof data === 'string' ? data : JSON.stringify(data));
      return true;
    }
    return false;
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  return { ...state, connect, disconnect, send };
}
