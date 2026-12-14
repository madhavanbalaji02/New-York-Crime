// A light haptic "tick" for touch interactions, where the device allows it.
//
// - Android browsers have the Vibration API: an 8 ms pulse feels like a tick.
// - iOS Safari has no vibration API, but since iOS 18 toggling an iOS-style switch
//   (<input type="checkbox" switch>) plays the system selection haptic. From iOS 26.5 it
//   only plays for a real finger tap, so glass bars on iPhone/iPad lay an invisible switch
//   over themselves (see needsTapLayer and useGlassLens).
// - Laptops and desktops have no web haptics, so this does nothing there.

let iosSwitch: HTMLLabelElement | null = null

function getIosSwitch() {
  if (iosSwitch && iosSwitch.isConnected) return iosSwitch
  const label = document.createElement('label')
  label.setAttribute('aria-hidden', 'true')
  label.style.cssText =
    'position:fixed;left:-9999px;top:0;width:1px;height:1px;overflow:hidden;opacity:0;pointer-events:none'
  const input = document.createElement('input')
  input.type = 'checkbox'
  input.setAttribute('switch', '')
  input.tabIndex = -1
  label.appendChild(input)
  document.body.appendChild(label)
  iosSwitch = label
  return label
}

export default function haptic() {
  try {
    if (typeof navigator.vibrate === 'function') {
      navigator.vibrate(8)
      return
    }
    getIosSwitch().click()
  } catch {
    /* haptics are a nicety; never let them throw */
  }
}

// A touch-first device without the Vibration API: iPhone or iPad
export function needsTapLayer() {
  if (typeof window === 'undefined') return false
  if (typeof navigator.vibrate === 'function') return false
  return !!window.matchMedia?.('(hover: none) and (pointer: coarse)').matches
}
