import React from 'react';

interface SkeletonProps {
  width?: string;
  height?: string;
  borderRadius?: string;
  count?: number;
  gap?: string;
  variant?: 'text' | 'circular' | 'rectangular' | 'card';
}

/**
 * Skeleton loading placeholder with shimmer animation.
 * Provides visual feedback while content is loading.
 */
const Skeleton: React.FC<SkeletonProps> = ({
  width = '100%',
  height = '1rem',
  borderRadius = '8px',
  count = 1,
  gap = '0.75rem',
  variant = 'rectangular',
}) => {
  const getVariantStyles = (): React.CSSProperties => {
    switch (variant) {
      case 'circular':
        return { width: height, height, borderRadius: '50%' };
      case 'text':
        return { width, height: '0.9rem', borderRadius: '4px' };
      case 'card':
        return { width, height: '120px', borderRadius: '12px' };
      default:
        return { width, height, borderRadius };
    }
  };

  const shimmerKeyframes = `
    @keyframes skeleton-shimmer {
      0% { background-position: -200% 0; }
      100% { background-position: 200% 0; }
    }
  `;

  return (
    <>
      <style>{shimmerKeyframes}</style>
      <div style={{ display: 'flex', flexDirection: 'column', gap }}>
        {Array.from({ length: count }).map((_, i) => (
          <div
            key={i}
            aria-hidden="true"
            style={{
              ...getVariantStyles(),
              background: 'linear-gradient(90deg, #1a1a2e 25%, #2a2a3e 50%, #1a1a2e 75%)',
              backgroundSize: '200% 100%',
              animation: 'skeleton-shimmer 1.5s ease-in-out infinite',
            }}
          />
        ))}
      </div>
    </>
  );
};

export default Skeleton;
