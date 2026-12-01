import React, { Component, ErrorInfo, ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
  errorInfo: ErrorInfo | null;
}

/**
 * React Error Boundary — catches JavaScript errors in child components
 * and displays a friendly fallback UI instead of crashing the entire app.
 */
class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo): void {
    this.setState({ errorInfo });
    console.error('[ErrorBoundary] Caught error:', error, errorInfo);
  }

  handleReset = (): void => {
    this.setState({ hasError: false, error: null, errorInfo: null });
  };

  render(): ReactNode {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback;
      }

      return (
        <div style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: '300px',
          padding: '2rem',
          fontFamily: 'Nunito, sans-serif',
          color: '#e0e0e0',
          textAlign: 'center',
        }}>
          <div style={{ fontSize: '3rem', marginBottom: '1rem' }}>⚠️</div>
          <h2 style={{ color: '#5b9bd5', marginBottom: '0.5rem' }}>
            Something went wrong
          </h2>
          <p style={{ color: '#999', marginBottom: '1.5rem', maxWidth: '400px' }}>
            An unexpected error occurred in this component.
            Your data is safe — try refreshing or click below.
          </p>
          <button
            onClick={this.handleReset}
            style={{
              padding: '0.75rem 2rem',
              backgroundColor: '#5b9bd5',
              color: 'white',
              border: 'none',
              borderRadius: '8px',
              cursor: 'pointer',
              fontSize: '1rem',
              fontFamily: 'Nunito, sans-serif',
              fontWeight: 600,
              transition: 'background-color 0.2s',
            }}
            onMouseOver={(e) => (e.currentTarget.style.backgroundColor = '#4a8ac4')}
            onMouseOut={(e) => (e.currentTarget.style.backgroundColor = '#5b9bd5')}
          >
            Try Again
          </button>
          {process.env.NODE_ENV === 'development' && this.state.error && (
            <details style={{
              marginTop: '1.5rem',
              textAlign: 'left',
              maxWidth: '600px',
              width: '100%',
              color: '#888',
              fontSize: '0.8rem',
            }}>
              <summary style={{ cursor: 'pointer', color: '#5b9bd5' }}>
                Error Details (dev only)
              </summary>
              <pre style={{
                background: '#1a1a2e',
                padding: '1rem',
                borderRadius: '8px',
                overflow: 'auto',
                marginTop: '0.5rem',
              }}>
                {this.state.error.toString()}
                {this.state.errorInfo?.componentStack}
              </pre>
            </details>
          )}
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
