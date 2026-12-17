import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
  fallbackTitle?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || 'Error inesperado en el módulo.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Module ErrorBoundary caught an error:', error, info.componentStack);
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="bg-amber-500/10 border border-amber-500/35 rounded-lg p-6 text-center space-y-3">
          <p className="text-sm font-bold text-amber-200 uppercase tracking-wider">
            {this.props.fallbackTitle || 'Falla temporal del módulo'}
          </p>
          <p className="text-xs text-white/75 max-w-md mx-auto">
            {this.state.errorMessage}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="px-4 py-1.5 rounded border border-[#42d1f5]/40 bg-[#42d1f5]/15 hover:bg-[#42d1f5]/25 text-xs text-white uppercase tracking-wider cursor-pointer"
          >
            Reintentar módulo
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
