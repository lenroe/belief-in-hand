// Service worker for hosts that cannot send HTTP headers (such as GitHub Pages). It adds the two headers that make the
// page cross-origin isolated, so that the demo can run its networks on several threads. Only the page itself and
// worker scripts pass through it; every other request is left to the browser. index.html registers it when needed.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.mode !== "navigate" && !["worker", "sharedworker"].includes(request.destination)) return;
  event.respondWith(fetch(request).then((response) => {
    if (response.status === 0) return response; // a redirect, followed by the browser
    const headers = new Headers(response.headers);
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    const body = [101, 204, 205, 304].includes(response.status) ? null : response.body;
    return new Response(body, { status: response.status, statusText: response.statusText, headers });
  }));
});
