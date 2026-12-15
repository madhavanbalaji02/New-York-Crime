// The app icon (public/favicon.svg: Manhattan at dusk), shown beside the
// wordmark so the header and the browser tab carry the same mark. An original
// mark for this project, not an official NYC logo. Decorative next to text
// that already says "NYC Crime", so it has empty alt text.
export function CityMark({ className }: { className?: string }) {
  return <img src="/favicon.svg" alt="" className={className} draggable={false} />
}
