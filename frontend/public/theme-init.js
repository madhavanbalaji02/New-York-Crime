// Apply the saved theme before the first paint, so the page never flashes.
// Loaded from index.html as a blocking script; kept out of the bundle and out of inline HTML so
// the Content Security Policy can allow scripts from 'self' only.
try {
  if (localStorage.getItem('theme') === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark')
    document.querySelector('meta[name="theme-color"]').setAttribute('content', '#0b1519')
  }
} catch (e) {
  // Storage blocked (private mode): keep the light theme.
}
