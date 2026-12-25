const CACHE_NAME = "agrismart-offline-v4";
const ASSETS_TO_CACHE = [
    "/static/css/style.css",
    "/static/js/main.js",
    "/static/images/hero-farm.png",
    "/static/images/ai-showcase.png"
];

self.addEventListener("install", (event) => {
    self.skipWaiting();
    event.waitUntil(
        caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS_TO_CACHE)).catch(() => {})
    );
});

self.addEventListener("activate", (event) => {
    event.waitUntil(
        caches.keys().then((keys) =>
            Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
        ).then(() => self.clients.claim())
    );
});

self.addEventListener("fetch", (event) => {
    if (event.request.method !== "GET") return;
    const url = new URL(event.request.url);
    // Never cache dynamic HTML/API routes in Service Worker so model status & session data are always live
    if (!url.pathname.startsWith("/static/")) return;

    event.respondWith(
        fetch(event.request)
            .then((resp) => {
                if (resp && resp.ok && resp.type === "basic") {
                    const clone = resp.clone();
                    caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => {});
                }
                return resp;
            })
            .catch(async () => {
                const cached = await caches.match(event.request);
                if (cached) return cached;
                return new Response("Offline", {
                    status: 503,
                    headers: { "Content-Type": "text/plain; charset=utf-8" }
                });
            })
    );
});
