// ── Visit counter: counterapi.dev (zero setup) ────────────────────────────
// ── Active sessions: Firebase Realtime Database (optional) ───────────────
//
// To enable active sessions:
//  1. https://console.firebase.google.com → New project
//  2. Build → Realtime Database → Create → Start in TEST mode
//  3. Copy the URL (https://YOUR-PROJECT-default-rtdb.firebaseio.com)
//  4. Paste it below:
const FIREBASE_URL = 'https://rust-learn-guide-default-rtdb.europe-west1.firebasedatabase.app';

const NS          = 'arsatyants-rust-learn';
const SESSION_ID  = sessionStorage.getItem('_sid') || (() => {
  const id = Math.random().toString(36).slice(2);
  sessionStorage.setItem('_sid', id);
  return id;
})();
let _heartbeat    = null;

// ── Visits ────────────────────────────────────────────────────────────────
async function trackVisit() {
  try {
    const r = await fetch(`https://api.counterapi.dev/v1/${NS}/total/up`);
    const d = await r.json();
    return d.count ?? null;
  } catch { return null; }
}

// ── Presence (Firebase REST) ───────────────────────────────────────────────
async function registerSession() {
  if (!FIREBASE_URL) return;
  const url = `${FIREBASE_URL}/sessions/${SESSION_ID}.json`;
  const write = () => fetch(url, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ts: Date.now() }),
  }).catch(() => {});
  await write();
  _heartbeat = setInterval(write, 25000);
}

async function removeSession() {
  if (!FIREBASE_URL) return;
  clearInterval(_heartbeat);
  // keepalive so it fires even during page unload
  navigator.sendBeacon && navigator.sendBeacon(
    `${FIREBASE_URL}/sessions/${SESSION_ID}.json`,
    new Blob(['null'], { type: 'application/json' })
  );
}

async function getOnline() {
  if (!FIREBASE_URL) return null;
  try {
    const r = await fetch(`${FIREBASE_URL}/sessions.json`);
    const d = await r.json();
    if (!d) return 0;
    const cutoff = Date.now() - 60000;
    return Object.values(d).filter(s => s && s.ts > cutoff).length;
  } catch { return null; }
}

// ── Widget ────────────────────────────────────────────────────────────────
function createWidget() {
  const style = document.createElement('style');
  style.textContent = `
    #aw{
      position:fixed;bottom:20px;left:20px;z-index:8000;
      background:#13161f;border:1px solid #2a2e42;
      border-radius:12px;padding:9px 16px;
      font-size:12px;font-family:'JetBrains Mono','Fira Code',monospace;
      color:#7a7f9a;display:flex;gap:18px;
      box-shadow:0 4px 24px rgba(0,0,0,.5);
      backdrop-filter:blur(6px);
      transition:opacity .2s;
      user-select:none;
    }
    #aw:hover{opacity:.8}
    #aw .aw-val{color:#e8eaf0;font-weight:700}
    #aw .aw-dot{
      display:inline-block;width:7px;height:7px;border-radius:50%;
      background:#3ecf8e;margin-right:5px;
      animation:aw-pulse 2s ease-in-out infinite;
    }
    @keyframes aw-pulse{0%,100%{opacity:1}50%{opacity:.4}}
  `;
  document.head.appendChild(style);

  const el = document.createElement('div');
  el.id = 'aw';
  el.innerHTML = `
    <span>👁 <span class="aw-val" id="aw-v">…</span></span>
    <span><span class="aw-dot"></span><span class="aw-val" id="aw-o">${FIREBASE_URL ? '…' : '—'}</span></span>
  `;
  el.title = FIREBASE_URL
    ? 'Total visits · Users online'
    : 'Total visits · (configure Firebase for live count)';
  document.body.appendChild(el);
}

function setVisits(n)  { const e = document.getElementById('aw-v'); if(e && n != null) e.textContent = n.toLocaleString(); }
function setOnline(n)  { const e = document.getElementById('aw-o'); if(e && n != null) e.textContent = n; }

// ── Init ─────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  createWidget();
  const [visits] = await Promise.all([trackVisit(), registerSession()]);
  setVisits(visits);
  const online = await getOnline();
  setOnline(online);

  if (FIREBASE_URL) {
    setInterval(async () => setOnline(await getOnline()), 30000);
  }
});

window.addEventListener('pagehide', removeSession);
window.addEventListener('beforeunload', removeSession);
