import haptic, { needsTapLayer } from './haptics'
import { MoonIcon, SunIcon } from './icons'
import { useTheme } from './theme'

// A native switch under a round glass button: on iPhone, Safari plays its own tick when
// a finger taps it; Android gets a short vibration instead.
export function ThemeToggle({ className = '' }: { className?: string }) {
  const { theme, toggle } = useTheme()
  const dark = theme === 'dark'
  return (
    <label className={`theme-toggle theme-switch ${className}`} title="Dark mode">
      <input
        type="checkbox"
        {...{ switch: '' }}
        role="switch"
        aria-label="Dark mode"
        checked={dark}
        onChange={toggle}
        onClick={(event) => {
          const native = event.nativeEvent as PointerEvent
          if (native.pointerType === 'touch' && !needsTapLayer()) haptic()
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.repeat) toggle()
        }}
      />
      <span className="theme-icon" key={theme}>
        {dark ? <MoonIcon /> : <SunIcon />}
      </span>
    </label>
  )
}
