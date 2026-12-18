import type { RouteMeta } from '../src/seo/routes.mjs'

export declare function structuredData(route: RouteMeta): object
export declare function headTags(route: RouteMeta): string
export declare function staticBody(route: RouteMeta): string
export declare function renderRoute(template: string, route: RouteMeta): string
export declare function fileFor(path: string): string
export declare function sitemap(): string
export declare function prerender(distDir: string): Promise<void>
