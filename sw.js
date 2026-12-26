/* Keeps the last good copy of the app on the phone, so it opens without a signal.
   Records are not touched here: they live in the browser's own storage. */
const NAME = 'pontoon-4affbc6bd3';
const CORE = ['./', 'app.js', 'css/app.css', 'manifest.webmanifest'];

self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(NAME).then(c => c.addAll(CORE.map(u => new Request(u, {cache: 'reload'})))));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(ks => Promise.all(ks.filter(k => k.startsWith('pontoon-') && k !== NAME).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== 'GET' || u.origin !== location.origin) return;
  const keep = a => { if (a.ok && a.status === 200) { const b = a.clone(); caches.open(NAME).then(c => c.put(r, b)).catch(() => {}); } return a; };
  const saved = () => caches.match(r, {ignoreSearch: true});
  if (u.pathname.includes('/assets/')) {                       // pictures and sound: saved copy first
    e.respondWith(saved().then(a => a || fetch(r).then(keep)));
  } else {                                                     // the program: newest first, saved copy when the signal is poor
    e.respondWith(new Promise((yes, no) => {
      let done = false;
      const late = setTimeout(() => saved().then(a => { if (a && !done) { done = true; yes(a); } }), 4000);
      fetch(r).then(keep).then(a => { clearTimeout(late); if (!done) { done = true; yes(a); } },
        err => { clearTimeout(late); saved().then(a => { if (done) return; done = true; a ? yes(a) : no(err); }); });
    }));
  }
});
