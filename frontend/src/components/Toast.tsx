import React, { useEffect, useState, useCallback } from 'react';

type ToastType = 'success' | 'error' | 'warning' | 'info';

interface ToastProps {
  message: string;
  type?: ToastType;
  duration?: number;
  onClose?: () => void;
}

const TOAST_COLORS: Record<ToastType, { bg: string; border: string; icon: string }> = {
  success: { bg: '#1a3a2a', border: '#2ecc71', icon: '✅' },
  error: { bg: '#3a1a1a', border: '#e74c3c', icon: '❌' },
  warning: { bg: '#3a3a1a', border: '#f39c12', icon: '⚠️' },
  info: { bg: '#1a2a3a', border: '#5b9bd5', icon: 'ℹ️' },
};

/**
 * Animated toast notification component.
 * Auto-dismisses after the specified duration.
 */
const Toast: React.FC<ToastProps> = ({
  message,
  type = 'info',
  duration = 4000,
  onClose,
}) => {
  const [isVisible, setIsVisible] = useState(false);
  const [isExiting, setIsExiting] = useState(false);
  const colors = TOAST_COLORS[type];

  const handleClose = useCallback(() => {
    setIsExiting(true);
    setTimeout(() => {
      setIsVisible(false);
      onClose?.();
    }, 300);
  }, [onClose]);

  useEffect(() => {
    // Trigger enter animation
    requestAnimationFrame(() => setIsVisible(true));

    const timer = setTimeout(handleClose, duration);
    return () => clearTimeout(timer);
  }, [duration, handleClose]);

  return (
    <div
      role="alert"
      aria-live="polite"
      style={{
        position: 'fixed',
        top: '1.5rem',
        right: '1.5rem',
        zIndex: 9999,
        display: 'flex',
        alignItems: 'center',
        gap: '0.75rem',
        padding: '1rem 1.5rem',
        borderRadius: '12px',
        backgroundColor: colors.bg,
        border: `1px solid ${colors.border}`,
        color: '#e0e0e0',
        fontFamily: 'Nunito, sans-serif',
        fontSize: '0.95rem',
        boxShadow: '0 8px 32px rgba(0, 0, 0, 0.3)',
        transition: 'all 0.3s ease',
        transform: isVisible && !isExiting
          ? 'translateX(0)'
          : 'translateX(120%)',
        opacity: isVisible && !isExiting ? 1 : 0,
        maxWidth: '400px',
      }}
    >
      <span style={{ fontSize: '1.2rem' }}>{colors.icon}</span>
      <span style={{ flex: 1 }}>{message}</span>
      <button
        onClick={handleClose}
        aria-label="Close notification"
        style={{
          background: 'none',
          border: 'none',
          color: '#888',
          cursor: 'pointer',
          fontSize: '1.1rem',
          padding: '0 0.25rem',
          lineHeight: 1,
        }}
      >
        ✕
      </button>
    </div>
  );
};

export default Toast;
