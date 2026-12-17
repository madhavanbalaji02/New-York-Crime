# Build the static bundle, then serve it from nginx. Two stages so the final
# image carries only the built assets — no node_modules, no toolchain.
FROM node:22-alpine AS build

WORKDIR /app

# Dependencies first so this layer caches across source-only changes.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .
# No VITE_API_BASE_URL: the app calls /api relative to its own origin, which
# nginx proxies to the backend. Same-origin means no CORS to configure.
RUN npm run build

FROM nginx:1.27-alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY nginx-site.conf /etc/nginx/nyc-site.conf
COPY nginx-security-headers.conf /etc/nginx/nyc-security-headers.conf
# Runs at container start, before nginx: writes /etc/nginx/edge-secret.conf from ORIGIN_SECRET.
COPY docker/40-edge-secret.sh /docker-entrypoint.d/40-edge-secret.sh

EXPOSE 80
