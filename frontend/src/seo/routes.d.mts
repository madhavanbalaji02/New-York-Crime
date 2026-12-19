export interface RouteMeta {
  path: string
  title: string
  description: string
  eyebrow: string
  h1: string
  intro: string
  crumb: string
  dataset?: boolean
}

export declare const SITE: {
  name: string
  shortName: string
  url: string
  image: string
  imageAlt: string
  author: string
  disclaimer: string
}
export declare const ROUTES: RouteMeta[]
export declare const REDIRECTS: { from: string; to: string }[]
export declare const NOT_FOUND: { title: string; description: string }
export declare function routeFor(pathname: string): RouteMeta | null
export declare function canonicalUrl(path: string): string
export declare function pageMeta(path: string): RouteMeta
