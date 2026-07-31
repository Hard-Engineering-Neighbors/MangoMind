// ─────────────────────────────────────────────────────────────────
// MangoMind Dashboard — main.js
// ─────────────────────────────────────────────────────────────────

const MAX_LOGS = 20;

const statusDot = document.getElementById('status-dot');
const statusLabel = document.getElementById('status-label');
const logsContainer = document.getElementById('logs-container');
const logsEmpty = document.getElementById('logs-empty');

// ── Counter elements & state ────────────────────────────────────
const COUNTER_MAP = {
    'Extra Class': { card: document.getElementById('cnt-extra'), num: document.getElementById('cnt-extra-num') },
    'Class I': { card: document.getElementById('cnt-class1'), num: document.getElementById('cnt-class1-num') },
    'Class II': { card: document.getElementById('cnt-class2'), num: document.getElementById('cnt-class2-num') },
    'For Processing': { card: document.getElementById('cnt-proc'), num: document.getElementById('cnt-proc-num') },
};
const counts = { 'Extra Class': 0, 'Class I': 0, 'Class II': 0, 'For Processing': 0 };

function incrementCounter(classification) {
    const entry = COUNTER_MAP[classification];
    if (!entry) return;
    counts[classification] = (counts[classification] || 0) + 1;
    entry.num.textContent = counts[classification];
    // Restart bump animation
    entry.card.classList.remove('bump');
    void entry.card.offsetWidth; // force reflow
    entry.card.classList.add('bump');
    entry.card.addEventListener('animationend', () => entry.card.classList.remove('bump'), { once: true });
}

const CLASS_CSS = {
    'Extra Class': 'extra-class',
    'Class I': 'class-i',
    'Class II': 'class-ii',
    'For Processing': 'for-processing',
};

const CLASS_LABEL = {
    'Extra Class': 'Extra Class',
    'Class I': 'Class I',
    'Class II': 'Class II',
    'For Processing': 'For Processing',
};

function setLive() { statusDot.className = 'status-dot live'; statusLabel.textContent = 'Ready'; }
function setSorting() { statusDot.className = 'status-dot sorting'; statusLabel.textContent = 'Sorting...'; }
function setConnecting() { statusDot.className = 'status-dot'; statusLabel.textContent = 'Connecting...'; }

function formatTimestamp(iso) {
    const d = new Date(iso);
    const pad = n => String(n).padStart(2, '0');
    const yy = String(d.getFullYear()).slice(-2);
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())}-${yy} | ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function addLog(data) {
    if (logsEmpty) logsEmpty.style.display = 'none';

    const css = CLASS_CSS[data.classification] || 'for-processing';
    const label = CLASS_LABEL[data.classification] || data.classification;

    const row = document.createElement('div');
    row.className = `log-row ${css}`;
    row.innerHTML = `<span class="log-class">${label}</span><span class="log-time">${formatTimestamp(data.timestamp)}</span>`;
    logsContainer.insertBefore(row, logsContainer.firstChild);

    const rows = logsContainer.querySelectorAll('.log-row');
    if (rows.length > MAX_LOGS) rows[rows.length - 1].remove();
}

// ── SSE connection ──────────────────────────────────────────────
function connect() {
    setConnecting();
    const src = new EventSource('/log_stream');

    src.onopen = () => setLive();

    src.addEventListener('scan', e => {
        const data = JSON.parse(e.data);
        setSorting();
        addLog(data);
        incrementCounter(data.classification);
        setTimeout(setLive, 3000);
    });

    src.onerror = () => {
        setConnecting();
        src.close();
        setTimeout(connect, 3000);
    };
}

// ── Video feed reconnect ────────────────────────────────────────
const vid = document.getElementById('video-feed');
vid.onerror = () => setTimeout(() => { vid.src = `/video_feed?t=${Date.now()}`; }, 2000);

connect();

