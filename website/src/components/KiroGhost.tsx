import pose1Url from '../assets/ghost-poses/pose-1.svg'

interface KiroGhostProps {
  size?: number
  className?: string
}

/** The mascot mark — renders the active brand asset from ghost-poses/pose-1.svg. */
export function KiroGhost({ size = 40, className = '' }: KiroGhostProps) {
  const h = Math.round(size * 1.3)
  return (
    <img
      src={pose1Url}
      width={size}
      height={h}
      alt=""
      aria-hidden="true"
      className={className}
      style={{ objectFit: 'contain' }}
    />
  )
}
