// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

const _isTauriOrigin =
  location.hostname === 'tauri.localhost' ||
  location.hostname.endsWith('.tauri.localhost') ||
  location.protocol === 'tauri:' ||
  location.protocol === 'asset:';
const API_BASE = (!_isTauriOrigin && (location.protocol === 'http:' || location.protocol === 'https:'))
  ? ''
  : 'http://127.0.0.1:8090';
const STORE_KEY = 'felsic_studio_sessions_v1';
const EXPERT_KEY = 'felsic_studio_expert_v1';
const TOKEN_KEY = 'felsic_studio_api_token_v1';
let apiToken = '';
try { apiToken = localStorage.getItem(TOKEN_KEY) || ''; } catch (e) {}

const _nativeFetch = window.fetch.bind(window);
function showAuthOverlay(errMsg) {
  const ov = document.getElementById('authOverlay');
  if (!ov) return;
  if (!ov.classList.contains('hidden') && !errMsg) return;
  const errEl = document.getElementById('authErr');
  if (errEl) {
    if (errMsg) { errEl.textContent = errMsg; errEl.classList.remove('hidden'); }
    else { errEl.classList.add('hidden'); }
  }
  ov.classList.remove('hidden');
  const inp = document.getElementById('authTokenInput');
  if (inp) inp.focus();
}

window.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : (input && input.url ? input.url : '');
  const isApi = url.startsWith('/v1/') || (API_BASE && url.startsWith(API_BASE + '/v1/'));
  const opts = init ? Object.assign({}, init) : {};
  if (isApi && apiToken) {
    const hdrs = new Headers(opts.headers || {});
    if (!hdrs.has('Authorization')) hdrs.set('Authorization', 'Bearer ' + apiToken);
    opts.headers = hdrs;
  }
  const resp = await _nativeFetch(input, opts);
  if (isApi && resp.status === 401) {
    showAuthOverlay(apiToken ? i18n('auth_invalid') : '');
  }
  return resp;
};

function applyMediaSrc(el, fullUrl) {
  if (!el || !fullUrl) return;
  if (!apiToken) {
    el.src = fullUrl;
    return;
  }
  const baseUrl = fullUrl.split('?')[0];
  fetch(baseUrl).then(r => {
    if (!r.ok) return null;
    return r.blob();
  }).then(blob => {
    if (!blob || !el.isConnected) return;
    el.src = URL.createObjectURL(blob);
  }).catch(() => {});
}

const MAX_ATTACH_BYTES = 1 * 1024 * 1024;
const ALLOWED_IMG_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
let pendingImage = null; // { name, type, dataUrl }

function renderAttachPreview() {
  const box = document.getElementById('attachPreview');
  if (!box) return;
  box.innerHTML = '';
  if (!pendingImage) {
    box.classList.add('hidden');
    return;
  }
  box.classList.remove('hidden');
  const img = document.createElement('img');
  img.className = 'attach-thumb';
  img.alt = pendingImage.name;
  img.src = pendingImage.dataUrl;
  const name = document.createElement('span');
  name.className = 'attach-name';
  name.textContent = pendingImage.name;
  const rm = document.createElement('button');
  rm.type = 'button';
  rm.className = 'attach-remove';
  rm.textContent = '\u00d7';
  rm.setAttribute('aria-label', i18n('attach_remove'));
  rm.title = i18n('attach_remove');
  rm.addEventListener('click', clearPendingImage);
  box.appendChild(img);
  box.appendChild(name);
  box.appendChild(rm);
}

function clearPendingImage() {
  pendingImage = null;
  const input = document.getElementById('imgFileInput');
  if (input) input.value = '';
  renderAttachPreview();
}

function handleAttachFile(file) {
  if (!file) return;
  if (!ALLOWED_IMG_TYPES.has(file.type)) {
    clearPendingImage();
    const box = document.getElementById('attachPreview');
    if (box) {
      box.classList.remove('hidden');
      box.textContent = i18n('attach_bad_type');
    }
    return;
  }
  if (file.size > MAX_ATTACH_BYTES) {
    clearPendingImage();
    const box = document.getElementById('attachPreview');
    if (box) {
      box.classList.remove('hidden');
      box.textContent = i18n('attach_too_large');
    }
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const result = typeof reader.result === 'string' ? reader.result : '';
    if (!result.startsWith('data:image/')) return;
    pendingImage = { name: file.name, type: file.type, dataUrl: result };
    renderAttachPreview();
  };
  reader.readAsDataURL(file);
}

const LANG_KEY = 'felsic_studio_lang_v1';
const CHAT_MODEL_KEY = 'felsic_studio_chat_model_v1';
const IMG_MODEL_KEY = 'felsic_studio_img_model_v1';
let strataModels = [];
let selectedChatModel = '';
let selectedImageModel = 'klein-9b';
try { selectedChatModel = localStorage.getItem(CHAT_MODEL_KEY) || ''; } catch (e) {}
try {
  const savedImg = localStorage.getItem(IMG_MODEL_KEY);
  if (savedImg === 'klein-9b' || savedImg === 'h3-image') selectedImageModel = savedImg;
} catch (e) {}

const I18N = window.FELSIC_LOCALES || {};

let currentLang = 'en';
function i18n(key) {
  return (I18N[currentLang] && I18N[currentLang][key]) || (I18N.en && I18N.en[key]) || key;
}

function gpuModeLabel(mode) {
  const expert = document.body.classList.contains('expert');
  let label;
  if (mode === 'cross') label = i18n('mode_cross');
  else if (mode === 'split') label = i18n('mode_split');
  else label = mode ? String(mode) : 'Unknown';
  return expert ? `${label} (${mode || 'unknown'})` : label;
}

function updateGpuModeButtons() {
  const isDualGpu = gpuCount >= 2;
  const label = gpuModeLabel(gpuMode);
  const title = (gpuMode === 'cross' ? i18n('mode_cross_desc') : i18n('mode_split_desc')) + ' ' + i18n('click_switch');
  const pill = document.getElementById('gpuModePill');
  if (pill) {
    pill.textContent = label;
    pill.title = title;
    pill.className = 'pill ' + gpuMode + ' expert-only' + (isDualGpu ? '' : ' hidden');
  }
  const mBtn = document.getElementById('monitorModeBtn');
  if (mBtn) {
    mBtn.textContent = label;
    mBtn.title = title;
    mBtn.className = 'pill ' + gpuMode + (isDualGpu ? '' : ' hidden');
  }
}

function setTxt(id, key) {
  const el = document.getElementById(id);
  if (el) el.textContent = i18n(key);
}

function applyLanguage(lang) {
  currentLang = I18N[lang] ? lang : 'en';
  try { localStorage.setItem(LANG_KEY, currentLang); } catch (e) {}
  document.documentElement.lang = currentLang;
  const sel = document.getElementById('langSelect');
  if (sel) {
    sel.value = currentLang;
    sel.setAttribute('aria-label', i18n('lang_label'));
  }
  setTxt('newSessionBtn', 'new_creation');
  if (typeof activeView !== 'undefined' && activeView === 'models') setTxt('topTitle', 'models');
  else if (typeof activeView !== 'undefined' && activeView === 'tasks') setTxt('topTitle', 'tasks');
  else if (typeof activeView !== 'undefined' && activeView === 'monitor') setTxt('topTitle', 'monitor');
  else if (!activeSessionId) setTxt('topTitle', 'top_new');
  setTxt('heroTitle', 'hero_title');
  const hintEl = document.getElementById('hintLine');
  if (hintEl) hintEl.innerHTML = i18n('hint_line');
  setTxt('pillImage', 'img_chip');
  setTxt('pillVideo', 'video_chip');
  setTxt('pillChat', 'chat_chip');
  const sendBtn = document.getElementById('sendBtn');
  if (sendBtn) sendBtn.title = i18n('send_title');
  const ps = document.getElementById('presetSelect');
  if (ps && ps.options.length === 5) {
    ps.options[0].textContent = i18n('preset_fast');
    ps.options[1].textContent = i18n('preset_sharp');
    ps.options[2].textContent = i18n('preset_hd');
    ps.options[3].textContent = i18n('preset_land');
    ps.options[4].textContent = i18n('preset_port');
  }
  const modelsH = document.querySelector('#view-models h2');
  if (modelsH) modelsH.textContent = i18n('models');
  const modelsSub = document.querySelector('#view-models .desc');
  if (modelsSub) modelsSub.textContent = i18n('models_sub');
  const discH = document.getElementById('discoverHeading');
  if (discH) discH.textContent = i18n('discover_title');
  const attachBtn = document.getElementById('attachImgBtn');
  if (attachBtn) {
    attachBtn.title = i18n('attach_img');
    attachBtn.setAttribute('aria-label', i18n('attach_img'));
  }
  setTxt('authTitle', 'auth_title');
  setTxt('authDesc', 'auth_desc');
  setTxt('authSubmitBtn', 'auth_connect');
  const authInp = document.getElementById('authTokenInput');
  if (authInp) authInp.placeholder = i18n('auth_placeholder');
  if (pendingImage) renderAttachPreview();
  const sbLabel = document.querySelector('.sb-label');
  if (sbLabel) sbLabel.textContent = i18n('recent');
  const expSpan = document.querySelector('#expertSwitch > span');
  if (expSpan) expSpan.textContent = i18n('expert_mode');
  const navMap = { models: 'models', tasks: 'tasks', monitor: 'monitor' };
  const navIcon = { models: '\u25A3 ', tasks: '\u25F7 ', monitor: '\u25C9 ' };
  document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
    const v = btn.dataset.view;
    if (navMap[v]) btn.textContent = navIcon[v] + i18n(navMap[v]);
  });
  document.querySelectorAll('.code-copy:not(.copied)').forEach(btn => {
    btn.textContent = i18n('code_copy');
  });
  updateGpuModeButtons();
  renderHistory();
  if (typeof activeView !== 'undefined' && activeView === 'models') refreshModels();
  setTaskMode(taskMode, false);
}

let taskMode = 'image';
let gpuMode = 'cross';
let gpuCount = 0;
let modelState = { strata: false, klein: false, h3Image: false, h3Video: false };
let sessions = [];
let activeSessionId = null;
let activeView = 'home';

function loadState() {
  let expert = false;
  try { expert = localStorage.getItem(EXPERT_KEY) === '1'; } catch (e) {}
  document.body.classList.toggle('expert', expert);
  const sw = document.getElementById('expertSwitch');
  if (sw) sw.setAttribute('aria-checked', expert ? 'true' : 'false');
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
    sessions = Array.isArray(raw)
      ? raw.filter(s => s && typeof s.id === 'string' && typeof s.title === 'string' && Array.isArray(s.turns))
      : [];
  } catch (e) { sessions = []; }
  renderHistory();
}

function saveSessions() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(sessions.slice(0, 30))); } catch (e) {}
}

function toggleExpertMode() {
  const on = !document.body.classList.contains('expert');
  document.body.classList.toggle('expert', on);
  updateGpuModeButtons();
  const sw = document.getElementById('expertSwitch');
  if (sw) sw.setAttribute('aria-checked', on ? 'true' : 'false');
  try { localStorage.setItem(EXPERT_KEY, on ? '1' : '0'); } catch (e) {}
  if (!on) {
    document.getElementById('advDrawer').classList.add('hidden');
    document.getElementById('advBtn').classList.remove('open');
    if (activeView === 'monitor' || activeView === 'tasks') showView('home');
  }
  updateModelSub();
}

function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const openBtn = document.getElementById('openSbBtn');
  sb.classList.toggle('collapsed');
  openBtn.style.display = sb.classList.contains('collapsed') ? 'inline-flex' : 'none';
}

function showView(name) {
  activeView = name;
  ['home','models','monitor','tasks'].forEach(v => {
    document.getElementById('view-' + v).classList.toggle('hidden', v !== name);
  });
  document.querySelectorAll('.nav-item').forEach(b => {
    b.classList.toggle('active', b.dataset.view === name);
  });
  if (name === 'tasks') {
    setTxt('topTitle', 'tasks');
    refreshTasks();
  } else if (name === 'models') {
    setTxt('topTitle', 'models');
    refreshModels();
  } else if (name === 'monitor') {
    setTxt('topTitle', 'monitor');
    refreshGpus();
  } else if (!activeSessionId) {
    setTxt('topTitle', 'top_new');
  }
}

function deleteSession(id) {
  const target = sessions.find(s => s.id === id);
  if (target && Array.isArray(target.turns)) {
    target.turns.forEach(t => {
      if (t && t.job_id && activeJobTimers.has(t.job_id)) {
        clearInterval(activeJobTimers.get(t.job_id));
        activeJobTimers.delete(t.job_id);
      }
    });
  }
  sessions = sessions.filter(s => s.id !== id);
  saveSessions();
  if (activeSessionId === id) {
    newSession();
  } else {
    renderHistory();
  }
}

function renderHistory() {
  const list = document.getElementById('historyList');
  list.innerHTML = '';
  if (!sessions.length) {
    const empty = document.createElement('div');
    empty.style.cssText = 'padding:8px 10px;font-size:12px;color:var(--subtle)';
    empty.textContent = i18n('no_creations');
    list.appendChild(empty);
    return;
  }
  sessions.forEach(s => {
    const row = document.createElement('div');
    row.className = 'hist-row' + (s.id === activeSessionId ? ' active' : '');
    const btn = document.createElement('button');
    btn.className = 'hist-item' + (s.id === activeSessionId ? ' active' : '');
    btn.type = 'button';
    btn.addEventListener('click', () => openSession(s.id));
    const titleSpan = document.createElement('span');
    titleSpan.className = 't';
    titleSpan.textContent = s.title;
    const countEl = document.createElement('small');
    countEl.textContent = String(s.turns ? s.turns.length : 0);
    btn.appendChild(titleSpan);
    btn.appendChild(countEl);
    const delBtn = document.createElement('button');
    delBtn.className = 'hist-del';
    delBtn.type = 'button';
    delBtn.textContent = '\u00d7';
    delBtn.title = i18n('delete_session');
    delBtn.setAttribute('aria-label', i18n('delete_session'));
    delBtn.addEventListener('click', ev => {
      ev.stopPropagation();
      deleteSession(s.id);
    });
    row.appendChild(btn);
    row.appendChild(delBtn);
    list.appendChild(row);
  });
}

function escapeHtml(str) {
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

/* --- Offline Rich Markdown, Syntax Highlighting & LaTeX Math Renderer --- */
const CODE_LANG_MAP = Object.assign(Object.create(null), {
  py: 'python', python: 'python', python3: 'python',
  html: 'html', htm: 'html', xml: 'html', svg: 'html',
  css: 'css', scss: 'css', less: 'css',
  js: 'js', javascript: 'js', jsx: 'js', ts: 'js', typescript: 'js', tsx: 'js', mjs: 'js',
  json: 'json', jsonc: 'json',
  c: 'cpp', h: 'cpp', cpp: 'cpp', cxx: 'cpp', cc: 'cpp', hpp: 'cpp', cu: 'cpp', cuda: 'cpp', cuh: 'cpp',
  rs: 'cpp', rust: 'cpp', go: 'cpp', java: 'cpp', cs: 'cpp',
  sh: 'sh', bash: 'sh', zsh: 'sh', shell: 'sh', ps1: 'sh', powershell: 'sh', yaml: 'sh', yml: 'sh', sql: 'sh'
});

const CODE_KEYWORDS = Object.assign(Object.create(null), {
  python: new Set([
    'and','as','assert','async','await','break','class','continue','def','del','elif','else','except',
    'finally','for','from','global','if','import','in','is','lambda','match','case','nonlocal','not',
    'or','pass','raise','return','try','while','with','yield'
  ]),
  js: new Set([
    'async','await','break','case','catch','class','const','continue','debugger','default','delete',
    'do','else','export','extends','finally','for','from','function','if','import','in','instanceof',
    'let','new','of','return','static','super','switch','this','throw','try','typeof','var','void',
    'while','with','yield','interface','type','enum','implements','private','public','protected','readonly'
  ]),
  cpp: new Set([
    'alignas','alignof','auto','break','case','catch','class','const','constexpr','consteval','continue',
    'default','delete','do','else','enum','explicit','extern','for','friend','goto','if','inline',
    'mutable','namespace','new','noexcept','operator','private','protected','public','register','return',
    'sizeof','static','static_assert','struct','switch','template','this','throw','try','typedef',
    'typename','union','using','virtual','volatile','while','fn','let','mut','pub','impl','trait','match',
    'func','package','defer','chan','select','range','go'
  ]),
  sh: new Set([
    'if','then','else','elif','fi','for','in','do','done','while','until','case','esac','function',
    'local','export','return','exit','set','unset','readonly','shift','SELECT','FROM','WHERE','JOIN',
    'LEFT','RIGHT','INNER','GROUP','ORDER','BY','INSERT','INTO','VALUES','UPDATE','DELETE','CREATE','TABLE','AS','AND','OR','NOT'
  ])
});

const CODE_BUILTINS = Object.assign(Object.create(null), {
  python: new Set([
    'int','float','str','bool','list','dict','tuple','set','bytes','object','type','print','len',
    'range','enumerate','zip','map','filter','sum','min','max','abs','sorted','reversed','open',
    'isinstance','issubclass','hasattr','getattr','setattr','super','self','cls','Exception','ValueError',
    'TypeError','KeyError','RuntimeError','StopIteration','any','all','round','format','input','id','hash'
  ]),
  js: new Set([
    'console','window','document','Math','JSON','Date','Array','Object','String','Number','Boolean',
    'Promise','Set','Map','WeakMap','Symbol','RegExp','Error','URL','fetch','setTimeout','setInterval',
    'clearTimeout','clearInterval','requestAnimationFrame','HTMLElement','Event','parseInt','parseFloat',
    'isNaN','isFinite','Infinity'
  ]),
  cpp: new Set([
    'void','bool','char','short','int','long','float','double','signed','unsigned','size_t','ptrdiff_t',
    'int8_t','int16_t','int32_t','int64_t','uint8_t','uint16_t','uint32_t','uint64_t','float2','float4',
    'std','string','vector','map','unordered_map','unique_ptr','shared_ptr','span','optional','printf',
    '__global__','__device__','__host__','__shared__','__forceinline__','__restrict__','dim3','cudaStream_t',
    'cudaError_t','threadIdx','blockIdx','blockDim','gridDim'
  ]),
  sh: new Set([
    'echo','printf','cd','ls','grep','sed','awk','find','curl','git','python3','node','cmake','mkdir','rm','cp','mv','chmod','cat'
  ])
});

const CODE_LITERALS = new Set([
  'True','False','None','true','false','null','undefined','NaN','nullptr','NULL','nil'
]);

function normalizeCodeLang(langRaw) {
  const clean = String(langRaw || '').trim().toLowerCase().replace(/[^a-z0-9_+#-]/g, '');
  return {
    label: clean || 'code',
    family: CODE_LANG_MAP[clean] || 'plain'
  };
}

function tokSpan(cls, txt) {
  return cls ? ('<span class="' + cls + '">' + escapeHtml(txt) + '</span>') : escapeHtml(txt);
}

function highlightCssCode(src) {
  const n = src.length;
  let out = '';
  let i = 0;
  let depth = 0;
  let inValue = false;

  while (i < n) {
    const ch = src[i];
    if (ch === '/' && src[i + 1] === '*') {
      let j = src.indexOf('*/', i + 2);
      j = j === -1 ? n : j + 2;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < n && src[j] !== ch) {
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else j++;
      }
      if (j < n) j++;
      out += tokSpan('tok-str', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '{') { depth++; inValue = false; out += tokSpan('tok-op', ch); i++; continue; }
    if (ch === '}') { depth = Math.max(0, depth - 1); inValue = false; out += tokSpan('tok-op', ch); i++; continue; }
    if (ch === ';' || ch === '\n') {
      if (ch === ';') inValue = false;
      out += ch === ';' ? tokSpan('tok-op', ch) : ch;
      i++;
      continue;
    }
    if (ch === ':' && depth > 0 && !inValue) {
      inValue = true;
      out += tokSpan('tok-op', ch);
      i++;
      continue;
    }
    if (ch === '@' && /[a-zA-Z-]/.test(src[i + 1] || '')) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      out += tokSpan('tok-kw', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '#' && /[0-9a-fA-F]{3,8}\b/.test(src.slice(i + 1, i + 9)) && inValue) {
      let j = i + 1;
      while (j < n && /[0-9a-fA-F]/.test(src[j])) j++;
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (inValue && (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(src[i + 1] || '')) || (ch === '-' && /[0-9.]/.test(src[i + 1] || '')))) {
      let j = i + 1;
      while (j < n && /[0-9.]/.test(src[j])) j++;
      while (j < n && /[a-zA-Z%]/.test(src[j])) j++;
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (depth === 0 && (ch === '.' || ch === '#') && /[a-zA-Z_-]/.test(src[i + 1] || '')) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      out += tokSpan(ch === '.' ? 'tok-fn' : 'tok-attr', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[a-zA-Z_-]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      const word = src.slice(i, j);
      if (depth > 0 && !inValue) {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        out += tokSpan(src[k] === ':' ? 'tok-prop' : 'tok-fn', word);
      } else if (depth > 0 && inValue) {
        out += tokSpan(src[j] === '(' ? 'tok-fn' : 'tok-typ', word);
      } else {
        out += tokSpan('tok-tag', word);
      }
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightHtmlTag(tagSrc) {
  const n = tagSrc.length;
  let out = '';
  let i = 0;
  if (tagSrc.startsWith('</')) {
    out += tokSpan('tok-op', '</');
    i = 2;
  } else if (tagSrc.startsWith('<')) {
    out += tokSpan('tok-op', '<');
    i = 1;
  }
  let nameStart = i;
  while (i < n && /[a-zA-Z0-9:_-]/.test(tagSrc[i])) i++;
  if (i > nameStart) out += tokSpan('tok-tag', tagSrc.slice(nameStart, i));

  while (i < n) {
    const ch = tagSrc[i];
    if (ch === '/' && tagSrc[i + 1] === '>') {
      out += tokSpan('tok-op', '/>');
      i += 2;
      continue;
    }
    if (ch === '>') {
      out += tokSpan('tok-op', '>');
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < n && tagSrc[j] !== ch) j++;
      if (j < n) j++;
      out += tokSpan('tok-str', tagSrc.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '=') {
      out += tokSpan('tok-op', '=');
      i++;
      continue;
    }
    if (/[a-zA-Z0-9:@_.-]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9:@_.-]/.test(tagSrc[j])) j++;
      out += tokSpan('tok-attr', tagSrc.slice(i, j));
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightHtmlCode(src) {
  const n = src.length;
  const lowerSrc = src.toLowerCase();
  const openComment = '<' + '!--';
  const closeComment = '--' + '>';
  const closeScript = '<' + '/script>';
  const closeStyle = '<' + '/style>';
  let out = '';
  let i = 0;

  while (i < n) {
    if (src.startsWith(openComment, i)) {
      let j = src.indexOf(closeComment, i + 4);
      j = j === -1 ? n : j + 3;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (src.startsWith('<!', i)) {
      let j = src.indexOf('>', i + 2);
      j = j === -1 ? n : j + 1;
      out += tokSpan('tok-kw', src.slice(i, j));
      i = j;
      continue;
    }
    if (src[i] === '<' && /[a-zA-Z\/]/.test(src[i + 1] || '')) {
      let j = i + 1;
      let quote = '';
      while (j < n) {
        const c = src[j];
        if (quote) {
          if (c === quote) quote = '';
        } else if (c === '"' || c === "'") {
          quote = c;
        } else if (c === '>') {
          j++;
          break;
        }
        j++;
      }
      const tagStr = src.slice(i, j);
      out += highlightHtmlTag(tagStr);
      i = j;

      const lowerTag = tagStr.toLowerCase();
      if (/^<style\b/.test(lowerTag) && !lowerTag.endsWith('/>')) {
        const endIdx = lowerSrc.indexOf(closeStyle, i);
        const bodyEnd = endIdx === -1 ? n : endIdx;
        if (bodyEnd > i) {
          out += highlightCssCode(src.slice(i, bodyEnd));
          i = bodyEnd;
        }
      } else if (/^<script\b/.test(lowerTag) && !lowerTag.endsWith('/>')) {
        const endIdx = lowerSrc.indexOf(closeScript, i);
        const bodyEnd = endIdx === -1 ? n : endIdx;
        if (bodyEnd > i) {
          out += highlightGenericCode(src.slice(i, bodyEnd), 'js');
          i = bodyEnd;
        }
      }
      continue;
    }
    let j = i + 1;
    while (j < n && src[j] !== '<') j++;
    out += escapeHtml(src.slice(i, j));
    i = j;
  }
  return out;
}

function highlightGenericCode(src, family) {
  const n = src.length;
  const kwSet = CODE_KEYWORDS[family] || CODE_KEYWORDS.js;
  const biSet = CODE_BUILTINS[family] || CODE_BUILTINS.js;
  const hashComment = (family === 'python' || family === 'sh');
  const slashComment = (family === 'js' || family === 'cpp' || family === 'json' || family === 'plain');
  let out = '';
  let i = 0;

  while (i < n) {
    const ch = src[i];
    const next = src[i + 1] || '';

    if (hashComment && ch === '#') {
      let j = src.indexOf('\n', i);
      j = j === -1 ? n : j;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (family === 'cpp' && ch === '#') {
      let k = i - 1;
      while (k >= 0 && (src[k] === ' ' || src[k] === '\t')) k--;
      if (k < 0 || src[k] === '\n') {
        let j = i + 1;
        while (j < n && /[a-zA-Z0-9_]/.test(src[j])) j++;
        out += tokSpan('tok-kw', src.slice(i, j));
        i = j;
        continue;
      }
    }
    if (slashComment && ch === '/' && next === '/') {
      let j = src.indexOf('\n', i + 2);
      j = j === -1 ? n : j;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (slashComment && ch === '/' && next === '*') {
      let j = src.indexOf('*/', i + 2);
      j = j === -1 ? n : j + 2;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (family === 'python' && /^[frbuFRBU]{1,2}["']/.test(src.slice(i, i + 3))) {
      let qStart = i + 1;
      if (/[frbuFRBU]/.test(src[qStart])) qStart++;
      const q = src[qStart];
      const triple = src.slice(qStart, qStart + 3) === q + q + q;
      let j = qStart + (triple ? 3 : 1);
      while (j < n) {
        if (triple && src.slice(j, j + 3) === q + q + q) { j += 3; break; }
        if (!triple && src[j] === q) { j++; break; }
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else j++;
      }
      out += tokSpan('tok-str', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '"' || ch === "'" || (ch === '`' && (family === 'js' || family === 'sh'))) {
      const triple = (family === 'python' && ch !== '`' && src.slice(i, i + 3) === ch + ch + ch);
      let j = i + (triple ? 3 : 1);
      while (j < n) {
        if (triple && src.slice(j, j + 3) === ch + ch + ch) { j += 3; break; }
        if (!triple && src[j] === ch) { j++; break; }
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else if (!triple && ch !== '`' && src[j] === '\n') break;
        else j++;
      }
      const strTok = src.slice(i, j);
      if (family === 'json') {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        out += tokSpan(src[k] === ':' ? 'tok-prop' : 'tok-str', strTok);
      } else {
        out += tokSpan('tok-str', strTok);
      }
      i = j;
      continue;
    }
    if ((family === 'python' || family === 'js') && ch === '@' && /[a-zA-Z_]/.test(next)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_.]/.test(src[j])) j++;
      out += tokSpan('tok-attr', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[0-9]/.test(ch) && (i === 0 || !/[a-zA-Z0-9_]/.test(src[i - 1]))) {
      let j = i + 1;
      if (ch === '0' && /[xXbBoO]/.test(src[j] || '')) {
        j++;
        while (j < n && /[0-9a-fA-F_]/.test(src[j])) j++;
      } else {
        while (j < n && /[0-9_]/.test(src[j])) j++;
        if (src[j] === '.' && /[0-9]/.test(src[j + 1] || '')) {
          j++;
          while (j < n && /[0-9_]/.test(src[j])) j++;
        }
        if (/[eE]/.test(src[j] || '')) {
          let k = j + 1;
          if (src[k] === '+' || src[k] === '-') k++;
          if (/[0-9]/.test(src[k] || '')) {
            j = k + 1;
            while (j < n && /[0-9_]/.test(src[j])) j++;
          }
        }
        while (j < n && /[uUlLfFjJ]/.test(src[j])) j++;
      }
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[a-zA-Z_$]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_$]/.test(src[j])) j++;
      const word = src.slice(i, j);
      let cls = '';
      if (CODE_LITERALS.has(word)) cls = 'tok-num';
      else if (kwSet.has(word)) cls = 'tok-kw';
      else if (biSet.has(word)) cls = 'tok-typ';
      else {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        if (src[k] === '(') cls = 'tok-fn';
        else if (/^[A-Z][a-zA-Z0-9_]*$/.test(word) && word.length > 1) cls = 'tok-typ';
      }
      out += tokSpan(cls, word);
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightCodeHtml(code, langRaw) {
  const { family } = normalizeCodeLang(langRaw);
  if (family === 'html') return highlightHtmlCode(code);
  if (family === 'css') return highlightCssCode(code);
  return highlightGenericCode(code, family);
}

/* --- Recursive-Descent Offline LaTeX Math Renderer --- */
const MATH_SYMBOLS = Object.assign(Object.create(null), {
  alpha: '\u03B1', beta: '\u03B2', gamma: '\u03B3', delta: '\u03B4', epsilon: '\u03F5',
  varepsilon: '\u03B5', zeta: '\u03B6', eta: '\u03B7', theta: '\u03B8', vartheta: '\u03D1',
  iota: '\u03B9', kappa: '\u03BA', lambda: '\u03BB', mu: '\u03BC', nu: '\u03BD',
  xi: '\u03BE', pi: '\u03C0', varpi: '\u03D6', rho: '\u03C1', varrho: '\u03F1',
  sigma: '\u03C3', varsigma: '\u03C2', tau: '\u03C4', upsilon: '\u03C5', phi: '\u03D5',
  varphi: '\u03C6', chi: '\u03C7', psi: '\u03C8', omega: '\u03C9',
  Gamma: '\u0393', Delta: '\u0394', Theta: '\u0398', Lambda: '\u039B', Xi: '\u039E',
  Pi: '\u03A0', Sigma: '\u03A3', Upsilon: '\u03A5', Phi: '\u03A6', Psi: '\u03A8', Omega: '\u03A9',
  pm: '\u00B1', mp: '\u2213', times: '\u00D7', cdot: '\u00B7', div: '\u00F7', ast: '\u2217',
  star: '\u22C6', circ: '\u2218', bullet: '\u2022', oplus: '\u2295', otimes: '\u2297',
  le: '\u2264', leq: '\u2264', ge: '\u2265', geq: '\u2265', ne: '\u2260', neq: '\u2260',
  approx: '\u2248', equiv: '\u2261', cong: '\u2245', sim: '\u223C', simeq: '\u2243', propto: '\u221D',
  ll: '\u226A', gg: '\u226B',
  infty: '\u221E', partial: '\u2202', nabla: '\u2207', hbar: '\u210F', ell: '\u2113',
  Re: '\u211C', Im: '\u2111', aleph: '\u2135', wp: '\u2118',
  to: '\u2192', rightarrow: '\u2192', leftarrow: '\u2190', leftrightarrow: '\u2194',
  Rightarrow: '\u21D2', Leftarrow: '\u21D0', Leftrightarrow: '\u21D4', implies: '\u27F9',
  iff: '\u27FA', mapsto: '\u21A6', uparrow: '\u2191', downarrow: '\u2193',
  in: '\u2208', notin: '\u2209', ni: '\u220B', subset: '\u2282', subseteq: '\u2286',
  supset: '\u2283', supseteq: '\u2287', cup: '\u222A', cap: '\u2229', setminus: '\u2216',
  emptyset: '\u2205', varnothing: '\u2205',
  forall: '\u2200', exists: '\u2203', nexists: '\u2204', neg: '\u00AC', lnot: '\u00AC',
  land: '\u2227', lor: '\u2228', wedge: '\u2227', vee: '\u2228',
  perp: '\u22A5', parallel: '\u2225', angle: '\u2220', triangle: '\u25B3', square: '\u25A1',
  degree: '\u00B0', prime: '\u2032', therefore: '\u2234', because: '\u2235',
  dots: '\u2026', ldots: '\u2026', cdots: '\u22EF', vdots: '\u22EE', ddots: '\u22F1',
  langle: '\u27E8', rangle: '\u27E9', lfloor: '\u230A', rfloor: '\u230B', lceil: '\u2308', rceil: '\u2309',
  quad: '\u2003', qquad: '\u2003\u2003'
});

const MATH_BIGOPS = Object.assign(Object.create(null), {
  sum: '\u2211', prod: '\u220F', coprod: '\u2210',
  int: '\u222B', iint: '\u222C', iiint: '\u222D', oint: '\u222E',
  bigcup: '\u22C3', bigcap: '\u22C2', bigoplus: '\u2295', bigotimes: '\u2297',
  lim: 'lim', sup: 'sup', inf: 'inf', max: 'max', min: 'min'
});

const MATH_FUNCS = new Set([
  'sin','cos','tan','cot','sec','csc','arcsin','arccos','arctan',
  'sinh','cosh','tanh','ln','log','exp','det','gcd','deg','arg','dim','ker','hom','Pr','mod','pmod','sgn','tr'
]);

const MATH_BB = Object.assign(Object.create(null), {
  R: '\u211D', N: '\u2115', Z: '\u2124', Q: '\u211A', C: '\u2102', H: '\u210D', P: '\u2119', E: '\uD835\uDD3C'
});

const MATH_DELIMS = Object.assign(Object.create(null), {
  pmatrix: ['(', ')'], bmatrix: ['[', ']'], Bmatrix: ['{', '}'],
  vmatrix: ['|', '|'], Vmatrix: ['\u2016', '\u2016'], cases: ['{', '']
});

const MATH_SPACED_OPS = new Set([
  'pm','mp','times','cdot','div','le','leq','ge','geq','ne','neq','approx','equiv','cong','sim','simeq',
  'propto','to','rightarrow','leftarrow','leftrightarrow','Rightarrow','Leftarrow','Leftrightarrow','implies',
  'iff','mapsto','in','notin','subset','subseteq','supset','supseteq','cup','cap','land','lor'
]);

function renderLatexMathHtml(rawTex, isDisplay) {
  const src = String(rawTex || '').trim();
  if (!src) return '';
  let steps = 0;
  const MAX_STEPS = 4000;
  const MAX_DEPTH = 24;
  const MAX_TABLE_PARTS = 128;

  const splitTopLevel = (body, sep) => {
    const parts = [];
    let cur = '';
    let brace = 0;
    let envDepth = 0;
    for (let k = 0; k < body.length; k++) {
      if (body.startsWith('\\begin{', k)) envDepth++;
      else if (body.startsWith('\\end{', k) && envDepth > 0) envDepth--;
      if (body[k] === '{' && body[k - 1] !== '\\') brace++;
      else if (body[k] === '}' && body[k - 1] !== '\\' && brace > 0) brace--;
      if (brace === 0 && envDepth === 0 && body.startsWith(sep, k)) {
        parts.push(cur);
        if (parts.length >= MAX_TABLE_PARTS) return parts;
        cur = '';
        k += sep.length - 1;
        continue;
      }
      cur += body[k];
    }
    parts.push(cur);
    return parts;
  };

  function parseLatexSub(text, disp, depth, checkLimit) {
    if (depth >= MAX_DEPTH || !text) return escapeHtml(text || '');
    let p = 0;
    const len = text.length;
    let out = '';

    const skipW = () => {
      while (p < len && (text[p] === ' ' || text[p] === '\t' || text[p] === '\n' || text[p] === '\r')) p++;
    };
    const readGroup = (o, c) => {
      skipW();
      if (p >= len || text[p] !== o) return null;
      p++;
      const st = p;
      let d = 1;
      while (p < len && d > 0) {
        if (text[p] === '\\' && p + 1 < len) { p += 2; continue; }
        if (text[p] === o) d++;
        else if (text[p] === c) d--;
        if (d > 0) p++;
      }
      const res = text.slice(st, p);
      if (p < len && text[p] === c) p++;
      return res;
    };
    const readArg = () => {
      skipW();
      if (p >= len) return '';
      if (text[p] === '{') return readGroup('{', '}') || '';
      if (text[p] === '\\') {
        const st = p++;
        if (p < len && /[a-zA-Z]/.test(text[p])) {
          while (p < len && /[a-zA-Z]/.test(text[p])) p++;
        } else if (p < len) {
          p++;
        }
        return text.slice(st, p);
      }
      return text[p++];
    };

    const readScriptPair = () => {
      let sub = null;
      let sup = null;
      for (let t = 0; t < 2; t++) {
        skipW();
        if (text.startsWith('\\limits', p)) { p += 7; skipW(); }
        else if (text.startsWith('\\nolimits', p)) { p += 9; skipW(); }
        if (p < len && text[p] === '_' && sub === null) {
          p++;
          sub = readArg();
        } else if (p < len && text[p] === '^' && sup === null) {
          p++;
          sup = readArg();
        } else {
          break;
        }
      }
      return { sub, sup };
    };

    const attachScripts = (atomHtml, isBigOp) => {
      const { sub, sup } = readScriptPair();
      if (sub === null && sup === null) return atomHtml;
      const subH = sub !== null ? parseLatexSub(sub, false, depth + 1, checkLimit) : '';
      const supH = sup !== null ? parseLatexSub(sup, false, depth + 1, checkLimit) : '';
      if (isBigOp && disp) {
        return '<span class="m-bigop">' +
          (sup !== null ? '<span class="m-bigop-up">' + supH + '</span>' : '') +
          '<span class="m-bigop-sym">' + atomHtml + '</span>' +
          (sub !== null ? '<span class="m-bigop-lo">' + subH + '</span>' : '') +
          '</span>';
      }
      if (sub !== null && sup !== null) {
        return atomHtml + '<span class="m-subsup"><span>' + supH + '</span><span>' + subH + '</span></span>';
      }
      if (sup !== null) return atomHtml + '<sup class="m-sup">' + supH + '</sup>';
      return atomHtml + '<sub class="m-sub">' + subH + '</sub>';
    };

    while (p < len) {
      if (checkLimit()) break;
      const ch = text[p];

      if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
        p++;
        continue;
      }

      if (ch === '{') {
        const inner = readGroup('{', '}');
        const innerHtml = parseLatexSub(inner || '', disp, depth + 1, checkLimit);
        out += attachScripts(innerHtml, false);
        continue;
      }

      if (ch === '}') { p++; continue; }

      if (ch === '^' || ch === '_') {
        const { sub, sup } = readScriptPair();
        if (sup !== null) out += '<sup class="m-sup">' + parseLatexSub(sup, false, depth + 1, checkLimit) + '</sup>';
        if (sub !== null) out += '<sub class="m-sub">' + parseLatexSub(sub, false, depth + 1, checkLimit) + '</sub>';
        continue;
      }

      if (ch === '\\') {
        p++;
        if (p >= len) break;
        const c1 = text[p];
        if (!/[a-zA-Z]/.test(c1)) {
          p++;
          if (c1 === '\\') out += '<br>';
          else if (c1 === ',' || c1 === ';') out += '&thinsp;';
          else if (c1 === ':') out += '&nbsp;';
          else if (c1 === '!') { /* negative thin space */ }
          else if (c1 === ' ') out += '&nbsp;';
          else if (c1 === '|') out += '\u2016';
          else out += escapeHtml(c1);
          continue;
        }
        const cmdStart = p;
        while (p < len && /[a-zA-Z]/.test(text[p])) p++;
        const cmd = text.slice(cmdStart, p);

        if (cmd === 'begin') {
          const env = (readGroup('{', '}') || '').trim();
          if (!env) {
            out += escapeHtml('\\begin');
            continue;
          }
          const beginTok = '\\begin{' + env + '}';
          const endTok = '\\end{' + env + '}';
          const isEscapedTok = (idx) => {
            let bs = 0;
            for (let q = idx - 1; q >= 0 && text[q] === '\\'; q--) bs++;
            return (bs & 1) === 1;
          };
          const findUnescaped = (tok, from) => {
            let pos = from;
            while (pos < len) {
              if (checkLimit()) return -1;
              const hit = text.indexOf(tok, pos);
              if (hit === -1) return -1;
              if (!isEscapedTok(hit)) return hit;
              pos = hit + 1;
            }
            return -1;
          };
          let endIdx = -1;
          let envDepth = 1;
          let scan = p;
          let nextBegin = findUnescaped(beginTok, scan);
          let nextEnd = findUnescaped(endTok, scan);
          while (scan < len && nextEnd !== -1) {
            if (checkLimit()) break;
            if (nextBegin !== -1 && nextBegin < nextEnd) {
              envDepth++;
              scan = nextBegin + beginTok.length;
              nextBegin = findUnescaped(beginTok, scan);
              if (nextEnd < scan) nextEnd = findUnescaped(endTok, scan);
            } else {
              envDepth--;
              if (envDepth === 0) {
                endIdx = nextEnd;
                break;
              }
              scan = nextEnd + endTok.length;
              nextEnd = findUnescaped(endTok, scan);
              if (nextBegin !== -1 && nextBegin < scan) nextBegin = findUnescaped(beginTok, scan);
            }
          }
          const body = endIdx === -1 ? text.slice(p) : text.slice(p, endIdx);
          p = endIdx === -1 ? len : endIdx + endTok.length;
          const rows = splitTopLevel(body.trim(), '\\\\');
          if (env === 'aligned' || env === 'align' || env === 'align*' || env === 'gather' || env === 'gather*' || env === 'equation' || env === 'equation*') {
            let tbl = '<table class="m-aligned">';
            for (let ri = 0; ri < rows.length; ri++) {
              if (checkLimit()) break;
              const cols = splitTopLevel(rows[ri], '&');
              let rowHtml = '';
              for (let ci = 0; ci < cols.length; ci++) {
                if (checkLimit()) break;
                rowHtml += '<td>' + parseLatexSub(cols[ci], disp, depth + 1, checkLimit) + '</td>';
              }
              tbl += '<tr>' + rowHtml + '</tr>';
            }
            tbl += '</table>';
            out += tbl;
          } else {
            const dl = MATH_DELIMS[env] || ['', ''];
            const cls = env === 'cases' ? 'm-mat m-cases' : 'm-mat';
            let tbl = '<table class="' + cls + '">';
            for (let ri = 0; ri < rows.length; ri++) {
              if (checkLimit()) break;
              if (!rows[ri].trim()) continue;
              const cols = splitTopLevel(rows[ri], '&');
              let rowHtml = '';
              for (let ci = 0; ci < cols.length; ci++) {
                if (checkLimit()) break;
                rowHtml += '<td>' + parseLatexSub(cols[ci], false, depth + 1, checkLimit) + '</td>';
              }
              tbl += '<tr>' + rowHtml + '</tr>';
            }
            tbl += '</table>';
            out += '<span class="m-mat-wrap">' +
              (dl[0] ? '<span class="m-delim">' + escapeHtml(dl[0]) + '</span>' : '') +
              tbl +
              (dl[1] ? '<span class="m-delim">' + escapeHtml(dl[1]) + '</span>' : '') +
              '</span>';
          }
          continue;
        }

        if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac' || cmd === 'cfrac') {
          const num = readArg();
          const den = readArg();
          const html = '<span class="m-frac"><span class="m-num">' +
            parseLatexSub(num, false, depth + 1, checkLimit) +
            '</span><span class="m-den">' +
            parseLatexSub(den, false, depth + 1, checkLimit) +
            '</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'binom') {
          const a = readArg();
          const b = readArg();
          const html = '<span class="m-mat-wrap"><span class="m-delim">(</span><span class="m-frac">' +
            '<span class="m-num" style="border-bottom:none">' + parseLatexSub(a, false, depth + 1, checkLimit) + '</span>' +
            '<span class="m-den">' + parseLatexSub(b, false, depth + 1, checkLimit) + '</span>' +
            '</span><span class="m-delim">)</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'sqrt') {
          skipW();
          let rootIdx = null;
          if (p < len && text[p] === '[') rootIdx = readGroup('[', ']');
          const rad = readArg();
          const html = '<span class="m-sqrt">' +
            (rootIdx !== null ? '<span class="m-root-idx">' + parseLatexSub(rootIdx, false, depth + 1, checkLimit) + '</span>' : '') +
            '<svg class="m-rad-svg" viewBox="0 0 12 20" preserveAspectRatio="none" aria-hidden="true">' +
            '<polyline points="0.8,11.5 3.6,11.5 6.4,19 11.4,0.75 12,0.75" fill="none" stroke="currentColor" stroke-width="1.35" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>' +
            '</svg><span class="m-radicand">' +
            parseLatexSub(rad, false, depth + 1, checkLimit) +
            '</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'text' || cmd === 'textrm' || cmd === 'mbox' || cmd === 'operatorname') {
          const arg = readArg();
          out += attachScripts('<span class="m-rm">' + escapeHtml(arg) + '</span>', false);
          continue;
        }

        if (cmd === 'mathrm' || cmd === 'mathsf' || cmd === 'mathtt') {
          const arg = readArg();
          out += attachScripts('<span class="m-fn">' + escapeHtml(arg) + '</span>', false);
          continue;
        }

        if (cmd === 'mathbf' || cmd === 'boldsymbol' || cmd === 'bm') {
          const arg = readArg();
          out += attachScripts('<span class="m-bf">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'mathbb') {
          const arg = readArg().trim();
          const mapped = arg.split('').map(c => MATH_BB[c] || c).join('');
          out += attachScripts('<span class="m-bf">' + escapeHtml(mapped) + '</span>', false);
          continue;
        }

        if (cmd === 'overline' || cmd === 'bar') {
          const arg = readArg();
          out += attachScripts('<span class="m-over">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'underline') {
          const arg = readArg();
          out += attachScripts('<span class="m-under">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'hat' || cmd === 'widehat' || cmd === 'tilde' || cmd === 'widetilde' || cmd === 'vec' || cmd === 'dot' || cmd === 'ddot') {
          const arg = readArg();
          const marks = { hat: '\u02C6', widehat: '\u02C6', tilde: '~', widetilde: '~', vec: '\u2192', dot: '\u02D9', ddot: '\u00A8' };
          out += attachScripts('<span class="m-accent"><span class="m-accent-mark">' + marks[cmd] + '</span><span>' +
            parseLatexSub(arg, false, depth + 1, checkLimit) + '</span></span>', false);
          continue;
        }

        if (cmd === 'left' || cmd === 'right') {
          skipW();
          if (p < len && text[p] === '.') { p++; continue; }
          if (p < len && text[p] === '\\') {
            p++;
            if (p < len && !/[a-zA-Z]/.test(text[p])) {
              const d = text[p++];
              out += escapeHtml(d === '|' ? '\u2016' : d);
            } else {
              const ds = p;
              while (p < len && /[a-zA-Z]/.test(text[p])) p++;
              const dn = text.slice(ds, p);
              out += escapeHtml(MATH_SYMBOLS[dn] || dn);
            }
          } else if (p < len) {
            out += escapeHtml(text[p++]);
          }
          continue;
        }

        if (cmd === 'displaystyle' || cmd === 'textstyle' || cmd === 'scriptstyle' || cmd === 'limits' || cmd === 'nolimits' ||
            cmd === 'big' || cmd === 'Big' || cmd === 'bigg' || cmd === 'Bigg' || cmd === 'bigl' || cmd === 'bigr' || cmd === 'Bigl' || cmd === 'Bigr') {
          continue;
        }

        if (MATH_BIGOPS[cmd]) {
          const sym = escapeHtml(MATH_BIGOPS[cmd]);
          const atom = (cmd === 'lim' || cmd === 'sup' || cmd === 'inf' || cmd === 'max' || cmd === 'min')
            ? '<span class="m-fn">' + sym + '</span>'
            : sym;
          out += attachScripts(atom, true);
          continue;
        }

        if (MATH_FUNCS.has(cmd)) {
          out += attachScripts('<span class="m-fn">' + escapeHtml(cmd) + '</span>', false);
          continue;
        }

        if (MATH_SYMBOLS[cmd]) {
          const sym = escapeHtml(MATH_SYMBOLS[cmd]);
          if (MATH_SPACED_OPS.has(cmd)) out += '<span class="m-op">' + sym + '</span>';
          else out += attachScripts(sym, false);
          continue;
        }

        out += attachScripts('<span class="m-fn">' + escapeHtml(cmd) + '</span>', false);
        continue;
      }

      if (ch === '+' || ch === '-' || ch === '=' || ch === '<' || ch === '>') {
        p++;
        const sym = ch === '-' ? '\u2212' : escapeHtml(ch);
        out += '<span class="m-op">' + sym + '</span>';
        continue;
      }

      if (ch === "'") {
        p++;
        out += '\u2032';
        continue;
      }

      if (/[a-zA-Z]/.test(ch)) {
        p++;
        out += attachScripts('<span class="m-var">' + ch + '</span>', false);
        continue;
      }

      if (/[0-9]/.test(ch)) {
        let j = p + 1;
        while (j < len && /[0-9.]/.test(text[j])) j++;
        const num = text.slice(p, j);
        p = j;
        out += attachScripts(escapeHtml(num), false);
        continue;
      }

      p++;
      out += attachScripts(escapeHtml(ch), false);
    }

    return out;
  }

  return parseLatexSub(src, !!isDisplay, 0, () => ++steps > MAX_STEPS);
}

function buildCodeCardHtml(codeText, langRaw) {
  const { label, family } = normalizeCodeLang(langRaw);
  const dotCls = family !== 'plain' ? (' lang-' + family) : '';
  const highlighted = highlightCodeHtml(codeText, langRaw);
  return '<div class="code-card">' +
    '<div class="code-head">' +
    '<span class="code-lang"><span class="code-lang-dot' + dotCls + '"></span>' + escapeHtml(label) + '</span>' +
    '<button type="button" class="code-copy">' + escapeHtml(i18n('code_copy')) + '</button>' +
    '</div>' +
    '<pre class="code-pre"><code>' + highlighted + '</code></pre>' +
    '</div>';
}

function renderInlineMarkdown(text) {
  const s = String(text || '');
  const n = s.length;
  let out = '';
  let i = 0;

  while (i < n) {
    const ch = s[i];

    // Escaped punctuation (\$ \* \\ etc.)
    if (ch === '\\' && i + 1 < n && /[\\`*_{}[\]()#+\-.!$~|]/.test(s[i + 1])) {
      // Check for \( ... \) inline math or \[ ... \] display math first!
      if (s[i + 1] === '(') {
        const end = s.indexOf('\\)', i + 2);
        if (end !== -1 && end > i + 2) {
          out += '<span class="math-inline">' + renderLatexMathHtml(s.slice(i + 2, end), false) + '</span>';
          i = end + 2;
          continue;
        }
      }
      if (s[i + 1] === '[') {
        const end = s.indexOf('\\]', i + 2);
        if (end !== -1 && end > i + 2) {
          out += '<span class="math-block">' + renderLatexMathHtml(s.slice(i + 2, end), true) + '</span>';
          i = end + 2;
          continue;
        }
      }
      out += escapeHtml(s[i + 1]);
      i += 2;
      continue;
    }

    // Inline code (`...` or ``...``)
    if (ch === '`') {
      let ticks = 1;
      while (i + ticks < n && s[i + ticks] === '`') ticks++;
      const delim = s.slice(i, i + ticks);
      const end = s.indexOf(delim, i + ticks);
      if (end !== -1) {
        const code = s.slice(i + ticks, end).trim();
        out += '<code class="md-code-inline">' + escapeHtml(code) + '</code>';
        i = end + ticks;
        continue;
      }
    }

    // Inline embedded display math $$...$$
    if (ch === '$' && s[i + 1] === '$') {
      const end = s.indexOf('$$', i + 2);
      if (end !== -1 && end > i + 2) {
        out += '<span class="math-block">' + renderLatexMathHtml(s.slice(i + 2, end), true) + '</span>';
        i = end + 2;
        continue;
      }
    }

    // Inline math $...$ (strict currency-safe delimiter rules)
    if (ch === '$' && i + 1 < n && s[i + 1] !== '$' && !/\s/.test(s[i + 1])) {
      let j = i + 1;
      let found = -1;
      while (j < n) {
        if (s[j] === '\\' && j + 1 < n) { j += 2; continue; }
        if (s[j] === '\n') break;
        if (s[j] === '$' && s[j - 1] !== ' ' && s[j - 1] !== '\t' && s[j + 1] !== '$' && !/[0-9]/.test(s[j + 1] || '')) {
          found = j;
          break;
        }
        j++;
      }
      if (found !== -1 && found > i + 1) {
        out += '<span class="math-inline">' + renderLatexMathHtml(s.slice(i + 1, found), false) + '</span>';
        i = found + 1;
        continue;
      }
    }

    // Safe Markdown link [label](https://...)
    if (ch === '[') {
      const closeBr = s.indexOf(']', i + 1);
      if (closeBr !== -1 && s[closeBr + 1] === '(') {
        const closePar = s.indexOf(')', closeBr + 2);
        if (closePar !== -1) {
          const lbl = s.slice(i + 1, closeBr);
          const href = s.slice(closeBr + 2, closePar).trim();
          if (/^https?:\/\/[^\s<>"]+$/i.test(href)) {
            out += '<a class="md-link" href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' +
              renderInlineMarkdown(lbl) + '</a>';
            i = closePar + 1;
            continue;
          }
        }
      }
    }

    // Bold **...**
    if (ch === '*' && s[i + 1] === '*' && i + 2 < n && !/\s/.test(s[i + 2])) {
      const end = s.indexOf('**', i + 2);
      if (end !== -1 && end > i + 2 && !/\s/.test(s[end - 1])) {
        out += '<strong>' + renderInlineMarkdown(s.slice(i + 2, end)) + '</strong>';
        i = end + 2;
        continue;
      }
    }

    // Strikethrough ~~...~~
    if (ch === '~' && s[i + 1] === '~' && i + 2 < n && !/\s/.test(s[i + 2])) {
      const end = s.indexOf('~~', i + 2);
      if (end !== -1 && end > i + 2) {
        out += '<del>' + renderInlineMarkdown(s.slice(i + 2, end)) + '</del>';
        i = end + 2;
        continue;
      }
    }

    // Italic *...*
    if (ch === '*' && s[i + 1] !== '*' && i + 1 < n && !/\s/.test(s[i + 1])) {
      let j = i + 1;
      let end = -1;
      while (j < n) {
        if (s[j] === '\\' && j + 1 < n) { j += 2; continue; }
        if (s[j] === '*' && s[j + 1] !== '*' && s[j - 1] !== '*' && !/\s/.test(s[j - 1])) {
          end = j;
          break;
        }
        j++;
      }
      if (end !== -1 && end > i + 1) {
        out += '<em>' + renderInlineMarkdown(s.slice(i + 1, end)) + '</em>';
        i = end + 1;
        continue;
      }
    }

    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function renderMarkdownToHtml(rawText, depth = 0) {
  const MAX_QUOTE_DEPTH = 8;
  const lines = String(rawText || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const total = lines.length;
  const blocks = [];
  let i = 0;

  const isTableSep = (ln) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(ln || '');
  const splitTableCells = (ln) => {
    let t = (ln || '').trim();
    if (t.startsWith('|')) t = t.slice(1);
    if (t.endsWith('|')) t = t.slice(0, -1);
    return t.split('|').map(c => c.trim());
  };

  // True only when a line starts a standalone display math block (multi-line opener or closed cleanly at EOL)
  const isBlockMathOpener = (ln, openTok, closeTok) => {
    const tr = (ln || '').trim();
    if (!tr.startsWith(openTok)) return false;
    const rest = tr.slice(openTok.length);
    const sameClose = rest.lastIndexOf(closeTok);
    return sameClose === -1 || rest.slice(sameClose + closeTok.length).trim() === '';
  };

  const isSpecialStart = (idx) => {
    const ln = lines[idx];
    if (ln === undefined) return true;
    const tr = ln.trim();
    if (!tr) return true;
    if (/^\s{0,3}(`{3,}|~{3,})/.test(ln)) return true;
    if (isBlockMathOpener(ln, '$$', '$$') || isBlockMathOpener(ln, '\\[', '\\]')) return true;
    if (/^#{1,4}\s+/.test(tr)) return true;
    if (/^(\*{3,}|-{3,}|_{3,})\s*$/.test(tr)) return true;
    if (depth < MAX_QUOTE_DEPTH && /^\s*>\s?/.test(ln)) return true;
    if (/^\s*[-*+]\s+/.test(ln) || /^\s*\d+\.\s+/.test(ln)) return true;
    if (ln.includes('|') && idx + 1 < total && isTableSep(lines[idx + 1])) return true;
    return false;
  };

  while (i < total) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) { i++; continue; }

    // 1. Fenced code block (```lang or ~~~lang, supports streaming unclosed fence!)
    const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})\s*([^\s`~]*)/);
    if (fenceMatch) {
      const fenceChar = fenceMatch[1][0];
      const fenceLen = fenceMatch[1].length;
      const lang = fenceMatch[2] || '';
      const closeRe = new RegExp('^\\s{0,3}' + fenceChar + '{' + fenceLen + ',}\\s*$');
      const codeLines = [];
      i++;
      while (i < total && !closeRe.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < total) i++;
      blocks.push(buildCodeCardHtml(codeLines.join('\n'), lang));
      continue;
    }

    // 2. Display math block: $$...$$ (standalone line or multi-line; lines with trailing prose fall through to inline)
    if (isBlockMathOpener(line, '$$', '$$')) {
      const rest = trimmed.slice(2);
      const sameLineClose = rest.lastIndexOf('$$');
      if (sameLineClose !== -1) {
        blocks.push('<div class="math-block">' + renderLatexMathHtml(rest.slice(0, sameLineClose), true) + '</div>');
        i++;
        continue;
      }
      const mathLines = [];
      let trailingAfter = '';
      if (rest.trim()) mathLines.push(rest);
      i++;
      while (i < total) {
        const cur = lines[i];
        const endIdx = cur.indexOf('$$');
        if (endIdx !== -1) {
          const before = cur.slice(0, endIdx).trim();
          if (before) mathLines.push(before);
          trailingAfter = cur.slice(endIdx + 2).trim();
          i++;
          break;
        }
        mathLines.push(cur);
        i++;
      }
      blocks.push('<div class="math-block">' + renderLatexMathHtml(mathLines.join('\n'), true) + '</div>');
      if (trailingAfter) blocks.push('<p class="md-p">' + renderInlineMarkdown(trailingAfter) + '</p>');
      continue;
    }

    // 3. Display math block: \[...\] (standalone line or multi-line; lines with trailing prose fall through to inline)
    if (isBlockMathOpener(line, '\\[', '\\]')) {
      const rest = trimmed.slice(2);
      const sameLineClose = rest.lastIndexOf('\\]');
      if (sameLineClose !== -1) {
        blocks.push('<div class="math-block">' + renderLatexMathHtml(rest.slice(0, sameLineClose), true) + '</div>');
        i++;
        continue;
      }
      const mathLines = [];
      let trailingAfter = '';
      if (rest.trim()) mathLines.push(rest);
      i++;
      while (i < total) {
        const cur = lines[i];
        const endIdx = cur.indexOf('\\]');
        if (endIdx !== -1) {
          const before = cur.slice(0, endIdx).trim();
          if (before) mathLines.push(before);
          trailingAfter = cur.slice(endIdx + 2).trim();
          i++;
          break;
        }
        mathLines.push(cur);
        i++;
      }
      blocks.push('<div class="math-block">' + renderLatexMathHtml(mathLines.join('\n'), true) + '</div>');
      if (trailingAfter) blocks.push('<p class="md-p">' + renderInlineMarkdown(trailingAfter) + '</p>');
      continue;
    }

    // 4. Headings (# .. ####)
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      blocks.push('<h' + lvl + ' class="md-h' + lvl + '">' + renderInlineMarkdown(hMatch[2]) + '</h' + lvl + '>');
      i++;
      continue;
    }

    // 5. Horizontal rule
    if (/^(\*{3,}|-{3,}|_{3,})\s*$/.test(trimmed)) {
      blocks.push('<hr class="md-hr" />');
      i++;
      continue;
    }

    // 6. Blockquote (recursion capped at MAX_QUOTE_DEPTH)
    if (depth < MAX_QUOTE_DEPTH && /^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < total && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push('<blockquote class="md-quote">' + renderMarkdownToHtml(qLines.join('\n'), depth + 1) + '</blockquote>');
      continue;
    }

    // 7. GFM Table
    if (line.includes('|') && i + 1 < total && isTableSep(lines[i + 1])) {
      const headers = splitTableCells(line);
      i += 2;
      const bodyRows = [];
      while (i < total && lines[i].trim() && lines[i].includes('|')) {
        bodyRows.push(splitTableCells(lines[i]));
        i++;
      }
      let tbl = '<div class="md-table-wrap"><table class="md-table"><thead><tr>' +
        headers.map(h => '<th>' + renderInlineMarkdown(h) + '</th>').join('') +
        '</tr></thead><tbody>';
      bodyRows.forEach(row => {
        tbl += '<tr>' + headers.map((_, ci) => '<td>' + renderInlineMarkdown(row[ci] || '') + '</td>').join('') + '</tr>';
      });
      tbl += '</tbody></table></div>';
      blocks.push(tbl);
      continue;
    }

    // 8. Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < total && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
        i++;
      }
      blocks.push('<ul class="md-ul">' + items.map(it => '<li>' + renderInlineMarkdown(it) + '</li>').join('') + '</ul>');
      continue;
    }

    // 9. Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < total && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i++;
      }
      blocks.push('<ol class="md-ol">' + items.map(it => '<li>' + renderInlineMarkdown(it) + '</li>').join('') + '</ol>');
      continue;
    }

    // 10. Normal paragraph
    const pLines = [line];
    i++;
    while (i < total && !isSpecialStart(i)) {
      pLines.push(lines[i]);
      i++;
    }
    blocks.push('<p class="md-p">' + pLines.map(renderInlineMarkdown).join('<br>') + '</p>');
  }

  return blocks.join('');
}

const botBubbleRafs = new WeakMap();

function cancelBotBubbleRender(el) {
  if (!el) return;
  const rafId = botBubbleRafs.get(el);
  if (rafId) {
    cancelAnimationFrame(rafId);
    botBubbleRafs.delete(el);
  }
}

function setBotBubbleContent(el, rawText, isStreaming = false) {
  if (!el) return;
  const txt = String(rawText || '');
  el.dataset.rawText = txt;
  el.classList.add('md-rich');

  const commit = () => {
    botBubbleRafs.delete(el);
    if (!el.classList.contains('bubble-bot')) return;
    el.innerHTML = renderMarkdownToHtml(el.dataset.rawText || '');
    if (isStreaming && el.isConnected) {
      const stream = document.getElementById('stream');
      if (stream) stream.scrollTop = stream.scrollHeight;
    }
  };

  if (!isStreaming) {
    cancelBotBubbleRender(el);
    commit();
    return;
  }

  if (!botBubbleRafs.has(el)) {
    botBubbleRafs.set(el, requestAnimationFrame(commit));
  }
}

function appendBotBubbleChunk(el, chunk) {
  if (!el) return '';
  const nextRaw = (el.dataset.rawText !== undefined ? el.dataset.rawText : (el.textContent || '')) + String(chunk || '');
  setBotBubbleContent(el, nextRaw, true);
  return nextRaw;
}

function flushBotBubbleRender(el) {
  if (!el || el.dataset.rawText === undefined) return;
  setBotBubbleContent(el, el.dataset.rawText, false);
}

function copyTextFallback(text) {
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return !!ok;
  } catch (e) {
    return false;
  }
}


function safeOutputUrl(rawPath) {
  if (typeof rawPath !== 'string' || !rawPath.startsWith('/v1/outputs/')) return null;
  if (rawPath.includes('..') || rawPath.includes('\\')) return null;
  return API_BASE + rawPath;
}

async function downloadPng(fullUrl, filename) {
  try {
    const res = await fetch(fullUrl);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = objUrl;
    a.download = filename || 'felsic-image.png';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
  } catch (e) {
    window.open(fullUrl, '_blank', 'noopener');
  }
}

function newSession() {
  activeSessionId = null;
  document.getElementById('stream').innerHTML = '';
  document.getElementById('stream').classList.add('hidden');
  document.getElementById('hero').classList.remove('hidden');
  document.getElementById('hintLine').classList.remove('hidden');
  document.getElementById('centerStage').classList.remove('has-messages');
  document.getElementById('topTitle').textContent = i18n('top_new');
  document.getElementById('promptInput').value = '';
  renderHistory();
  showView('home');
}

let activeJobTimers = new Map();

function renderMediaResultCard(card, fullUrl, isVideo, mdl, elapsedMs, gpuIndex) {
  const expert = document.body.classList.contains('expert');
  const elapsed = Number(elapsedMs);
  const timeStr = (Number.isFinite(elapsed) && elapsed > 0) ? `${(elapsed / 1000).toFixed(1)}s` : '';
  const mLabel = isVideo ? 'H3 Video' : (mdl === 'h3-image' ? 'H3 Image' : 'Klein 9B');
  const label = expert
    ? (timeStr ? `${mLabel} · GPU ${gpuIndex} · ${timeStr}` : `${mLabel} · GPU ${gpuIndex}`)
    : (timeStr ? `${i18n('done_in')} ${timeStr}` : i18n('done_lbl'));
  card.innerHTML = '';
  if (isVideo) {
    const vid = document.createElement('video');
    vid.controls = true;
    vid.autoplay = true;
    vid.loop = true;
    vid.muted = true;
    vid.playsInline = true;
    vid.style.cssText = 'width:100%;max-height:512px;display:block;border-radius:10px';
    card.appendChild(vid);
    applyMediaSrc(vid, `${fullUrl}?t=${Date.now()}`);
  } else {
    const img = document.createElement('img');
    img.alt = 'Generated image';
    card.appendChild(img);
    applyMediaSrc(img, `${fullUrl}?t=${Date.now()}`);
  }
  const metaRow = document.createElement('div');
  metaRow.className = 'media-meta';
  const span = document.createElement('span');
  span.textContent = label;
  const dl = document.createElement('a');
  dl.href = fullUrl;
  dl.download = isVideo ? 'felsic-video.mp4' : 'felsic-image.png';
  dl.style.cssText = 'color:var(--cyan);text-decoration:none';
  dl.textContent = isVideo ? i18n('save_mp4') : i18n('save_png');
  dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, isVideo ? 'felsic-video.mp4' : 'felsic-image.png'); });
  metaRow.appendChild(span);
  metaRow.appendChild(dl);
  card.appendChild(metaRow);
}

function formatJobProgress(msg, isVideo) {
  const m = typeof msg === 'string' ? msg : '';
  if (m === 'encoding_prompt') return { label: i18n('prog_encoding'), pct: 10 };
  const sm = m.match(/^step_(\d+)_of_(\d+)$/);
  if (sm) {
    const cur = parseInt(sm[1], 10);
    const tot = Math.max(1, parseInt(sm[2], 10));
    const span = isVideo ? 65 : 70;
    const pct = Math.min(82, Math.round(15 + ((cur - 1) / tot) * span));
    return { label: `${i18n('prog_step')} ${cur}/${tot}…`, pct };
  }
  if (m === 'decoding_image') return { label: i18n('prog_decoding_img'), pct: 88 };
  if (m === 'decoding_video') return { label: i18n('prog_decoding_vid'), pct: 82 };
  if (m === 'decoding_audio') return { label: i18n('prog_decoding_aud'), pct: 92 };
  if (m === 'muxing_video') return { label: i18n('prog_muxing'), pct: 97 };
  if (m.startsWith('generating_')) return { label: i18n('prog_queued'), pct: 6 };
  return { label: i18n(isVideo ? 'creating_vid' : 'creating_img'), pct: 4 };
}

function buildLoadingCardHtml(label, pct) {
  const safePct = Math.max(2, Math.min(100, Number(pct) || 4));
  return `<div class="media-loading" role="status" aria-live="polite">
    <div class="media-progress-row">
      <span class="media-progress-label">${escapeHtml(label)}</span>
      <span class="media-progress-pct">${safePct}%</span>
    </div>
    <div class="media-progress-track"><div class="media-progress-fill" style="width:${safePct}%"></div></div>
  </div>`;
}

function updateLoadingCard(card, msg, isVideo) {
  if (!card || !card.isConnected) return;
  const info = formatJobProgress(msg, isVideo);
  const lbl = card.querySelector('.media-progress-label');
  const pctEl = card.querySelector('.media-progress-pct');
  const fill = card.querySelector('.media-progress-fill');
  if (lbl && pctEl && fill) {
    lbl.textContent = info.label;
    pctEl.textContent = `${info.pct}%`;
    fill.style.width = `${info.pct}%`;
  } else {
    card.innerHTML = buildLoadingCardHtml(info.label, info.pct);
  }
}

function pollMediaJob(session, record, card, isVideo, mdl) {
  const jobId = record.job_id;
  if (!jobId) return;
  if (activeJobTimers.has(jobId)) {
    clearInterval(activeJobTimers.get(jobId));
    activeJobTimers.delete(jobId);
  }
  const stream = document.getElementById('stream');
  let pollFailures = 0;
  const maxPollFailures = 10;
  const intervalMs = isVideo ? 700 : 450;
  const timer = setInterval(async () => {
    try {
      const jr = await fetch(API_BASE + '/v1/jobs/' + encodeURIComponent(jobId));
      if (!jr.ok) throw new Error('HTTP ' + jr.status);
      const j = await jr.json();
      pollFailures = 0;
      if (j.status === 'queued' || j.status === 'running') {
        updateLoadingCard(card, j.message, isVideo);
      } else if (j.status === 'completed') {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.output_url = j.output_url;
        record.elapsed_ms = j.elapsed_ms;
        record.gpu_index = j.gpu_index;
        saveSessions();
        const fullUrl = safeOutputUrl(j.output_url);
        if (card.isConnected) {
          if (fullUrl) {
            renderMediaResultCard(card, fullUrl, isVideo, mdl, j.elapsed_ms, j.gpu_index);
          } else {
            const errEl = document.createElement('div');
            errEl.className = 'bubble-err';
            errEl.textContent = 'Invalid output path returned by daemon.';
            card.replaceWith(errEl);
          }
          if (stream) stream.scrollTop = stream.scrollHeight;
        }
        refreshGpus();
      } else if (j.status === 'failed' || j.status === 'rejected') {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.error = j.message || (isVideo ? 'Video generation failed.' : 'Generation failed.');
        saveSessions();
        if (card.isConnected) {
          const errEl = document.createElement('div');
          errEl.className = 'bubble-err';
          errEl.textContent = record.error;
          card.replaceWith(errEl);
        }
        refreshGpus();
      }
    } catch (e) {
      pollFailures += 1;
      if (pollFailures >= maxPollFailures) {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.error = isVideo
          ? 'Lost connection to local engine while rendering video.'
          : 'Lost connection to local engine while rendering.';
        saveSessions();
        if (card.isConnected) {
          const errEl = document.createElement('div');
          errEl.className = 'bubble-err';
          errEl.textContent = record.error;
          card.replaceWith(errEl);
        }
      }
    }
  }, intervalMs);
  activeJobTimers.set(jobId, timer);
}

function openSession(id) {
  const s = sessions.find(x => x.id === id);
  if (!s) return;
  activeSessionId = id;
  const stream = document.getElementById('stream');
  stream.innerHTML = '';
  document.getElementById('hero').classList.add('hidden');
  document.getElementById('hintLine').classList.add('hidden');
  stream.classList.remove('hidden');
  document.getElementById('centerStage').classList.add('has-messages');
  document.getElementById('topTitle').textContent = s.title;

  (s.turns || []).forEach(t => {
    if (!t || typeof t !== 'object') return;
    const el = document.createElement('div');
    el.className = 'turn';
    const u = document.createElement('div');
    u.className = 'bubble-user';
    u.textContent = typeof t.prompt === 'string' ? t.prompt : '';
    el.appendChild(u);

    let rendered = false;
    if (t.kind === 'image' && t.output_url) {
      const fullUrl = safeOutputUrl(t.output_url);
      if (fullUrl) {
        const card = document.createElement('div');
        card.className = 'media-card';
        const img = document.createElement('img');
        img.alt = 'Generated image';
        const metaRow = document.createElement('div');
        metaRow.className = 'media-meta';
        const labelSpan = document.createElement('span');
        const elapsed = Number(t.elapsed_ms);
        const mLabel = t.model === 'h3-image' ? 'H3 Image' : 'Klein 9B';
        labelSpan.textContent = (Number.isFinite(elapsed) && elapsed > 0)
          ? `${mLabel} · ${(elapsed / 1000).toFixed(1)}s`
          : mLabel;
        const dl = document.createElement('a');
        dl.href = fullUrl;
        dl.download = 'felsic-image.png';
        dl.style.cssText = 'color:var(--cyan);text-decoration:none';
        dl.textContent = i18n('save_png');
        dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, 'felsic-image.png'); });
        metaRow.appendChild(labelSpan);
        metaRow.appendChild(dl);
        card.appendChild(img);
        card.appendChild(metaRow);
        el.appendChild(card);
        applyMediaSrc(img, fullUrl);
        rendered = true;
      }
    } else if (t.kind === 'video' && t.output_url) {
      const fullUrl = safeOutputUrl(t.output_url);
      if (fullUrl) {
        const card = document.createElement('div');
        card.className = 'media-card';
        const vid = document.createElement('video');
        vid.controls = true;
        vid.loop = true;
        vid.muted = true;
        vid.playsInline = true;
        vid.style.cssText = 'width:100%;max-height:512px;display:block;border-radius:10px';
        const metaRow = document.createElement('div');
        metaRow.className = 'media-meta';
        const labelSpan = document.createElement('span');
        const elapsed = Number(t.elapsed_ms);
        labelSpan.textContent = (Number.isFinite(elapsed) && elapsed > 0)
          ? `H3 Video · ${(elapsed / 1000).toFixed(1)}s`
          : 'H3 Video';
        const dl = document.createElement('a');
        dl.href = fullUrl;
        dl.download = 'felsic-video.mp4';
        dl.style.cssText = 'color:var(--cyan);text-decoration:none';
        dl.textContent = i18n('save_mp4');
        dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, 'felsic-video.mp4'); });
        metaRow.appendChild(labelSpan);
        metaRow.appendChild(dl);
        card.appendChild(vid);
        card.appendChild(metaRow);
        el.appendChild(card);
        applyMediaSrc(vid, fullUrl);
        rendered = true;
      }
    } else if (t.kind === 'chat' && t.reply) {
      const b = document.createElement('div');
      if (t.error) {
        b.className = 'bubble-err';
        b.textContent = t.reply;
      } else {
        b.className = 'bubble-bot';
        setBotBubbleContent(b, t.reply, false);
      }
      el.appendChild(b);
      rendered = true;
    }

    if (!rendered && (t.kind === 'image' || t.kind === 'video') && t.job_id && !t.output_url && !t.error) {
      const isVid = t.kind === 'video';
      const card = document.createElement('div');
      card.className = 'media-card';
      card.innerHTML = buildLoadingCardHtml(i18n(isVid ? 'creating_vid' : 'creating_img'), 4);
      el.appendChild(card);
      pollMediaJob(s, t, card, isVid, t.model || (isVid ? 'h3-video' : 'klein-9b'));
      rendered = true;
    }

    if (!rendered) {
      const b = document.createElement('div');
      b.className = 'bubble-err';
      b.textContent = t.error || (t.kind === 'image' ? 'Image unavailable or render interrupted.' : (t.kind === 'video' ? 'Video unavailable or render interrupted.' : 'No reply saved for this turn.'));
      el.appendChild(b);
    }
    stream.appendChild(el);
  });
  stream.scrollTop = stream.scrollHeight;
  renderHistory();
  showView('home');
}

function getOrCreateSession(firstPrompt) {
  let s = sessions.find(x => x.id === activeSessionId);
  if (!s) {
    const shortTitle = firstPrompt.slice(0, 32) + (firstPrompt.length > 32 ? '…' : '');
    s = { id: 's_' + Date.now(), title: shortTitle, turns: [] };
    sessions.unshift(s);
    activeSessionId = s.id;
    document.getElementById('topTitle').textContent = shortTitle;
  }
  return s;
}

function toggleAdv() {
  const d = document.getElementById('advDrawer');
  const b = document.getElementById('advBtn');
  d.classList.toggle('hidden');
  b.classList.toggle('open', !d.classList.contains('hidden'));
}

function applyPreset() {
  const [w, h] = document.getElementById('presetSelect').value.split('x');
  document.getElementById('optW').value = w;
  document.getElementById('optH').value = h;
}

function updateModelSub() {
  const expert = document.body.classList.contains('expert');
  if (taskMode === 'image') {
    document.getElementById('modelSub').textContent = expert
      ? (selectedImageModel === 'h3-image' ? 'H3 Image UD-Q2_K_XL · Media GPU' : 'Flux.2 Q4_0 · Media GPU')
      : i18n('sub_image');
  } else if (taskMode === 'video') {
    document.getElementById('modelSub').textContent = expert
      ? 'H3 FL2VA Q4_K_M · Media GPU'
      : i18n('sub_video');
  } else {
    document.getElementById('modelSub').textContent = expert
      ? 'Strata HTTP bridge · LLM GPU'
      : (modelState.strata ? i18n('sub_chat_ready') : i18n('sub_chat_off'));
  }
}

function applyImageModelDefaults() {
  const isH3 = selectedImageModel === 'h3-image';
  const optSteps = document.getElementById('optSteps');
  if (optSteps) optSteps.value = isH3 ? '6' : '4';
  const def = isH3 ? 1024 : 512;
  const presetSel = document.getElementById('presetSelect');
  const optW = document.getElementById('optW');
  const optH = document.getElementById('optH');
  if (presetSel) presetSel.value = def + 'x' + def;
  if (optW) optW.value = String(def);
  if (optH) optH.value = String(def);
}

function setTaskMode(m, applyDefaults = true) {
  taskMode = m;
  const isImg = m === 'image';
  const isVid = m === 'video';
  const isChat = m === 'chat';
  document.getElementById('pillImage').className = 'chip ' + (isImg ? 'img-active' : '');
  const pv = document.getElementById('pillVideo');
  if (pv) pv.className = 'chip ' + (isVid ? 'img-active' : '');
  document.getElementById('pillChat').className = 'chip ' + (isChat ? 'chat-active' : '');
  document.getElementById('presetSelect').classList.toggle('hidden', isChat);
  const imSw = document.getElementById('imageModelSwitch');
  const mTitle = document.getElementById('modelTitle');
  if (applyDefaults) {
    if (isImg) {
      applyImageModelDefaults();
    } else if (isVid) {
      const optSteps = document.getElementById('optSteps');
      const presetSel = document.getElementById('presetSelect');
      const optW = document.getElementById('optW');
      const optH = document.getElementById('optH');
      if (optSteps) optSteps.value = '8';
      if (presetSel && presetSel.value === '1024x1024') presetSel.value = '512x512';
      if (optW && optW.value === '1024') optW.value = '512';
      if (optH && optH.value === '1024') optH.value = '512';
    }
  }
  if (imSw) {
    imSw.classList.toggle('hidden', !isImg);
    imSw.querySelectorAll('.seg-btn').forEach(btn => {
      const act = btn.dataset.imgModel === selectedImageModel;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    });
  }
  if (mTitle) mTitle.classList.toggle('hidden', isImg);
  const cmSel = document.getElementById('chatModelSelect');
  if (cmSel) cmSel.classList.toggle('hidden', !isChat || strataModels.length === 0);
  const attachBtn = document.getElementById('attachImgBtn');
  if (attachBtn) attachBtn.classList.toggle('hidden', !isChat);
  if (!isChat) clearPendingImage();
  document.getElementById('advBtn').classList.toggle('hidden', isChat);
  if (isChat) document.getElementById('advDrawer').classList.add('hidden');

  document.getElementById('modelIcon').innerHTML = isImg ? '&#10022;' : (isVid ? '&#9654;' : '&#9679;');
  document.getElementById('modelTitle').textContent = isImg
    ? (selectedImageModel === 'h3-image' ? 'H3 Image' : 'Klein 9B')
    : (isVid ? 'H3 Video' : (selectedChatModel || i18n('chat_chip')));
  document.getElementById('heroSub').textContent = isImg ? i18n('hero_image') : (isVid ? i18n('hero_video') : i18n('hero_chat'));
  document.getElementById('promptInput').placeholder = isImg ? i18n('ph_image') : (isVid ? i18n('ph_video') : i18n('ph_chat'));
  updateModelSub();
  updateModelChip();
}

function updateModelChip() {
  const chip = document.getElementById('modelStatus');
  if (taskMode === 'image') {
    const ok = selectedImageModel === 'h3-image' ? modelState.h3Image : modelState.klein;
    chip.textContent = ok ? i18n('st_ready') : i18n('st_setup');
    chip.className = 'status-chip ' + (ok ? 'ready' : 'off');
  } else if (taskMode === 'video') {
    chip.textContent = modelState.h3Video ? i18n('st_ready') : i18n('st_setup');
    chip.className = 'status-chip ' + (modelState.h3Video ? 'ready' : 'off');
  } else {
    chip.textContent = modelState.strata ? i18n('st_connected') : i18n('st_not_connected');
    chip.className = 'status-chip ' + (modelState.strata ? 'ready' : 'off');
  }
}

function onComposerKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitPrompt();
  }
}

function fmtGiB(bytes) { return (bytes / (1024 ** 3)).toFixed(1) + ' GiB'; }

async function submitPrompt() {
  const input = document.getElementById('promptInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';

  const s = getOrCreateSession(text);
  document.getElementById('hero').classList.add('hidden');
  document.getElementById('hintLine').classList.add('hidden');
  const stream = document.getElementById('stream');
  stream.classList.remove('hidden');
  document.getElementById('centerStage').classList.add('has-messages');

  const turnEl = document.createElement('div');
  turnEl.className = 'turn';
  const u = document.createElement('div');
  u.className = 'bubble-user';
  u.textContent = text;
  turnEl.appendChild(u);
  stream.appendChild(turnEl);
  stream.scrollTop = stream.scrollHeight;

  if (taskMode === 'image') {
    await runImageTurn(s, turnEl, text);
  } else if (taskMode === 'video') {
    await runVideoTurn(s, turnEl, text);
  } else {
    await runChatTurn(s, turnEl, text);
  }
  renderHistory();
}

async function runImageTurn(session, turnEl, prompt) {
  const mdl = selectedImageModel || 'klein-9b';
  const record = { kind: 'image', model: mdl, prompt };
  session.turns.push(record);
  saveSessions();

  const card = document.createElement('div');
  card.className = 'media-card';
  card.innerHTML = buildLoadingCardHtml(i18n('creating_img'), 4);
  turnEl.appendChild(card);

  const defaultSteps = mdl === 'h3-image' ? 6 : 4;
  const rawSteps = parseInt(document.getElementById('optSteps').value, 10);
  const payload = {
    model: mdl,
    prompt,
    width: parseInt(document.getElementById('optW').value, 10) || 512,
    height: parseInt(document.getElementById('optH').value, 10) || 512,
    steps: (Number.isFinite(rawSteps) && rawSteps > 0) ? rawSteps : defaultSteps,
    seed: parseInt(document.getElementById('optSeed').value, 10) || 42
  };

  let r, job;
  try {
    r = await fetch(API_BASE + '/v1/images/generations', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    job = await r.json();
  } catch (e) {
    record.error = 'Local engine unreachable.';
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = record.error;
    card.replaceWith(errEl);
    return;
  }

  if (!r.ok) {
    const friendly = (job.message === 'split_mode_active_switch_to_cross_required')
      ? i18n('split_err')
      : (job.message || job.error || i18n('start_err'));
    record.error = friendly;
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = friendly;
    card.replaceWith(errEl);
    return;
  }

  record.job_id = job.id;
  saveSessions();
  pollMediaJob(session, record, card, false, mdl);
}

async function runVideoTurn(session, turnEl, prompt) {
  const record = { kind: 'video', model: 'h3-video', prompt };
  session.turns.push(record);
  saveSessions();

  const card = document.createElement('div');
  card.className = 'media-card';
  card.innerHTML = buildLoadingCardHtml(i18n('creating_vid'), 4);
  turnEl.appendChild(card);

  const rawSteps = parseInt(document.getElementById('optSteps').value, 10);
  const payload = {
    model: 'h3-video',
    prompt,
    width: parseInt(document.getElementById('optW').value, 10) || 512,
    height: parseInt(document.getElementById('optH').value, 10) || 512,
    steps: (Number.isFinite(rawSteps) && rawSteps > 0) ? rawSteps : 8,
    frames: 16,
    fps: 24,
    seed: parseInt(document.getElementById('optSeed').value, 10) || 42
  };

  let r, job;
  try {
    r = await fetch(API_BASE + '/v1/videos/generations', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    job = await r.json();
  } catch (e) {
    record.error = 'Local engine unreachable.';
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = record.error;
    card.replaceWith(errEl);
    return;
  }

  if (!r.ok) {
    const friendly = (job.message === 'split_mode_active_switch_to_cross_required')
      ? i18n('split_err')
      : (job.message || job.error || i18n('start_err'));
    record.error = friendly;
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = friendly;
    card.replaceWith(errEl);
    return;
  }

  record.job_id = job.id;
  saveSessions();
  pollMediaJob(session, record, card, true, 'h3-video');
}

async function runChatTurn(session, turnEl, text) {
  const record = { kind: 'chat', prompt: text };
  session.turns.push(record);

  const b = document.createElement('div');
  b.className = 'bubble-bot';
  b.style.color = 'var(--muted)';
  b.textContent = i18n('thinking');
  turnEl.appendChild(b);

  const modelToSend = (selectedChatModel && strataModels.includes(selectedChatModel)) ? selectedChatModel : 'strata-llm';
  const attached = pendingImage;
  clearPendingImage();
  const msgContent = attached
    ? [{ type: 'text', text }, { type: 'image_url', image_url: { url: attached.dataUrl } }]
    : text;
  try {
    const r = await fetch(API_BASE + '/v1/chat/completions', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ model: modelToSend, stream: true, messages: [{role:'user', content:msgContent}] })
    });
    if (r.ok && !modelState.strata) {
      modelState.strata = true;
      updateModelSub();
      updateModelChip();
    } else if (r.status === 503 && modelState.strata) {
      modelState.strata = false;
      updateModelSub();
      updateModelChip();
    }
    const ctype = (r.headers.get('content-type') || '').toLowerCase();
    if (r.ok && ctype.includes('text/event-stream') && r.body && r.body.getReader) {
      b.style.color = '';
      b.textContent = '';
      b.dataset.rawText = '';
      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      let fullReply = '';
      let streamErr = '';
      const streamEl = document.getElementById('stream');
      const processSseLine = (rawLine) => {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) return;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') return;
        try {
          const j = JSON.parse(payload);
          if (j && j.error) {
            streamErr = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
            return;
          }
          const delta = j && j.choices && j.choices[0] && j.choices[0].delta ? j.choices[0].delta : null;
          if (delta && typeof delta.content === 'string' && delta.content) {
            fullReply = appendBotBubbleChunk(b, delta.content);
          }
        } catch (e) {}
      };
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const rawLine of lines) processSseLine(rawLine);
      }
      if (buf.trim()) processSseLine(buf);
      if (streamErr && !fullReply) {
        cancelBotBubbleRender(b);
        delete b.dataset.rawText;
        record.error = streamErr;
        b.className = 'bubble-err';
        b.textContent = streamErr;
      } else if (!fullReply) {
        cancelBotBubbleRender(b);
        delete b.dataset.rawText;
        record.error = 'Empty streaming response.';
        b.className = 'bubble-err';
        b.textContent = record.error;
      } else {
        record.reply = fullReply;
        flushBotBubbleRender(b);
      }
      saveSessions();
      if (streamEl && b.isConnected) streamEl.scrollTop = streamEl.scrollHeight;
      return;
    }
    const txt = await r.text();
    if (!r.ok) {
      let friendly = 'Request failed (HTTP ' + r.status + ').';
      try {
        const j = JSON.parse(txt);
        if (j && j.error) {
          const errStr = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          friendly = errStr + (j.hint ? ' — ' + j.hint : '');
        }
      } catch (e) {
        const trimmed = (txt || '').trim();
        const isHtml = /^\s*<(!doctype|html|head|body)/i.test(trimmed);
        if (isHtml) {
          if (r.status === 524 || r.status === 504) {
            friendly = 'Request timed out (HTTP ' + r.status + '). The model may still be loading or generating — please retry.';
          } else if (r.status === 502 || r.status === 503) {
            friendly = 'Upstream engine unavailable (HTTP ' + r.status + '). Please retry in a moment.';
          } else {
            friendly = 'Request failed (HTTP ' + r.status + ').';
          }
        } else if (trimmed) {
          friendly = trimmed.slice(0, 240);
        }
      }
      cancelBotBubbleRender(b);
      b.className = 'bubble-err';
      b.style.color = '';
      delete b.dataset.rawText;
      b.textContent = friendly;
      record.error = friendly;
    } else {
      b.style.color = '';
      let reply = txt;
      try {
        const j = JSON.parse(txt);
        const rawContent = j && j.choices && j.choices[0] && j.choices[0].message ? j.choices[0].message.content : null;
        if (typeof rawContent === 'string') {
          reply = rawContent;
        } else if (Array.isArray(rawContent)) {
          reply = rawContent.map(p => (p && typeof p.text === 'string') ? p.text : '').filter(Boolean).join('\n') || JSON.stringify(rawContent);
        } else if (rawContent !== null && rawContent !== undefined) {
          reply = JSON.stringify(rawContent);
        }
      } catch (e) {}
      setBotBubbleContent(b, reply, false);
      record.reply = reply;
    }
  } catch (e) {
    cancelBotBubbleRender(b);
    b.className = 'bubble-err';
    b.style.color = '';
    delete b.dataset.rawText;
    b.textContent = 'Local engine unreachable.';
    record.error = b.textContent;
  }
  saveSessions();
  document.getElementById('stream').scrollTop = document.getElementById('stream').scrollHeight;
}

async function refreshGpus() {
  try {
    const r = await fetch(API_BASE + '/v1/system/gpus');
    if (r.status === 401) {
      document.getElementById('offlineBanner').classList.add('hidden');
      return;
    }
    const data = await r.json();
    document.getElementById('offlineBanner').classList.add('hidden');
    gpuMode = data.mode;
    gpuCount = Array.isArray(data.gpus) ? data.gpus.length : 0;
    updateGpuModeButtons();

    if (!data.gpus.length) {
      document.getElementById('sbGpuTitle').textContent = 'No CUDA GPU';
      document.getElementById('sbGpuSub').textContent = 'CPU fallback mode';
      document.getElementById('sbDot').className = 'dot off';
      document.getElementById('gpuGrid').innerHTML = '<div class="card">No CUDA devices detected.</div>';
      return;
    }

    document.getElementById('sbDot').className = 'dot';
    document.getElementById('sbGpuTitle').textContent = data.gpus.length >= 2 ? `Dual-GPU · ${gpuMode}` : data.gpus[0].name;
    document.getElementById('sbGpuSub').textContent = data.gpus.map(g => `GPU ${g.index}: ${fmtGiB(g.free_vram_bytes)} free`).join(' · ');

    document.getElementById('gpuGrid').innerHTML = data.gpus.map(g => {
      const used = Math.max(0, g.total_vram_bytes - g.free_vram_bytes) + g.leased_vram_bytes;
      const pct = Math.min(100, (used / Math.max(1, g.total_vram_bytes)) * 100);
      const role = (gpuMode === 'cross' && data.gpus.length >= 2) ? (g.index === 0 ? i18n('role_chat') : i18n('role_media')) : i18n('role_shared');
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <h3>GPU ${g.index} · ${role}</h3>
          <span class="badge">${fmtGiB(g.free_vram_bytes)} free</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:4px">${escapeHtml(g.name)}</div>
        <div class="vram-bar"><i style="width:${pct.toFixed(1)}%"></i></div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--subtle)">
          <span>Total: ${fmtGiB(g.total_vram_bytes)}</span>
          <span>Leased: ${fmtGiB(g.leased_vram_bytes)}</span>
        </div>
      </div>`;
    }).join('');
  } catch (e) {
    document.getElementById('offlineBanner').classList.remove('hidden');
  }
}

async function toggleGpuMode() {
  if (gpuCount < 2) return;
  const next = gpuMode === 'cross' ? 'split' : 'cross';
  await fetch(API_BASE + '/v1/system/mode', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({mode: next})
  });
  refreshGpus();
}

async function refreshStrataModels() {
  if (!modelState.strata) {
    strataModels = [];
    const cmSel = document.getElementById('chatModelSelect');
    if (cmSel) cmSel.classList.add('hidden');
    return;
  }
  try {
    const r = await fetch(API_BASE + '/v1/strata/models');
    if (!r.ok) return;
    const data = await r.json();
    const arr = Array.isArray(data.data) ? data.data : [];
    strataModels = arr.map(m => (m && typeof m.id === 'string') ? m.id : '').filter(Boolean);
    const cmSel = document.getElementById('chatModelSelect');
    if (!cmSel) return;
    cmSel.innerHTML = '';
    strataModels.forEach(id => {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = id;
      cmSel.appendChild(opt);
    });
    if (strataModels.length > 0) {
      if (!strataModels.includes(selectedChatModel)) {
        selectedChatModel = strataModels[0];
        try { localStorage.setItem(CHAT_MODEL_KEY, selectedChatModel); } catch (e) {}
      }
      cmSel.value = selectedChatModel;
      cmSel.classList.toggle('hidden', taskMode === 'image');
      if (taskMode !== 'image') {
        document.getElementById('modelTitle').textContent = selectedChatModel;
      }
    } else {
      cmSel.classList.add('hidden');
    }
  } catch (e) {}
}

async function refreshModels() {
  try {
    const r = await fetch(API_BASE + '/v1/models');
    const data = await r.json();
    const list = Array.isArray(data.data) ? data.data : [];
    const strataEntry = list.find(m => m && m.id === 'strata-llm');
    const kleinEntry = list.find(m => m && m.id === 'klein-9b');
    const h3ImgEntry = list.find(m => m && m.id === 'h3-image');
    const h3VidEntry = list.find(m => m && m.id === 'h3');
    modelState.strata = !!(strataEntry && strataEntry.status === 'attached');
    modelState.klein = !!(kleinEntry && kleinEntry.status === 'ready');
    modelState.h3Image = !!(h3ImgEntry && h3ImgEntry.status === 'ready');
    modelState.h3Video = !!(h3VidEntry && h3VidEntry.status === 'ready');
    updateModelSub();
    updateModelChip();
    if (modelState.strata) refreshStrataModels();

    const strataAdapter = (strataEntry && strataEntry.adapter) ? strataEntry.adapter : {};
    const strataState = strataAdapter.state || (modelState.strata ? 'connected' : 'not_installed');
    const rawInstallUrl = strataAdapter.install_url || 'https://github.com/cobra91/Strata-DualGPU/releases';
    const installUrl = (typeof rawInstallUrl === 'string' && rawInstallUrl.startsWith('https://'))
      ? rawInstallUrl
      : 'https://github.com/cobra91/Strata-DualGPU/releases';
    const strataDesc = modelState.strata
      ? i18n('strata_desc_connected')
      : (strataState === 'binary_ready' ? i18n('strata_desc_binary') : i18n('strata_desc_missing'));

    const labels = {
      'strata-llm': { title: 'Strata Chat LLM', desc: strataDesc },
      'klein-9b': { title: i18n('klein_title'), desc: modelState.klein ? i18n('klein_desc_ready') : i18n('klein_desc_missing') },
      'h3-image': { title: i18n('h3_img_title'), desc: modelState.h3Image ? i18n('h3_img_desc_ready') : i18n('h3_img_desc_missing') },
      'h3': { title: i18n('h3_title'), desc: modelState.h3Video ? i18n('h3_desc_ready') : i18n('h3_desc_missing') }
    };
    const grid = document.getElementById('modelsGrid');
    grid.innerHTML = list.map(m => {
      const ok = (m.status === 'ready' || m.status === 'attached');
      const info = labels[m.id] || { title: m.id, desc: m.kind };
      const pillLabel = ok ? i18n('st_ready') : (m.status === 'planned_phase4' ? i18n('st_coming_soon') : i18n('st_not_connected'));
      let actionHtml = '';
      if (m.id === 'strata-llm' && !modelState.strata) {
        if (strataState === 'binary_ready') {
          actionHtml = `<div style="margin-top:10px;display:flex;gap:8px;align-items:center">
            <button type="button" class="pill-btn active" id="strataConnectBtn">${escapeHtml(i18n('strata_connect_btn'))}</button>
            <span id="strataActionMsg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
          </div>`;
        } else {
          actionHtml = `<div style="margin-top:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <a class="pill-btn active" href="${escapeHtml(installUrl)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">${escapeHtml(i18n('strata_install_btn'))}</a>
            <button type="button" class="pill-btn" id="strataConnectBtn">${escapeHtml(i18n('strata_detect_btn'))}</button>
            <span id="strataActionMsg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
          </div>`;
        }
      }
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <h3>${escapeHtml(info.title)}</h3>
          <span class="badge ${ok ? 'completed' : ''}">${escapeHtml(pillLabel)}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:8px">${escapeHtml(info.desc)}</div>
        ${actionHtml}
      </div>`;
    }).join('');
    const connectBtn = document.getElementById('strataConnectBtn');
    if (connectBtn) {
      connectBtn.addEventListener('click', connectStrata);
    }
    refreshStrataProfiles(strataAdapter.active_profile || '');
    refreshCatalog();
  } catch (e) {}
}

async function refreshStrataProfiles(activeProfileId) {
  const heading = document.getElementById('profilesHeading');
  const grid = document.getElementById('profilesGrid');
  if (!grid || !heading) return;
  try {
    const r = await fetch(API_BASE + '/v1/strata/profiles');
    if (!r.ok) return;
    const data = await r.json();
    const list = Array.isArray(data.profiles) ? data.profiles : [];
    if (!list.length) {
      heading.classList.add('hidden');
      grid.innerHTML = '';
      return;
    }
    heading.textContent = i18n('profiles_title');
    heading.classList.remove('hidden');
    grid.innerHTML = list.map(p => {
      const isActive = (activeProfileId && p.id === activeProfileId);
      const tags = [];
      if (p.has_vision) tags.push('Vision');
      if (p.has_mtp) tags.push('MTP');
      if (p.has_dflash) tags.push('DFlash');
      const sub = [p.id].concat(tags).join(' · ');
      const btnTxt = isActive ? i18n('profile_stop_btn') : i18n('profile_load_btn');
      const btnCls = isActive ? 'pill-btn' : 'pill-btn active';
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <h3>${escapeHtml(p.shape_title || p.id)}</h3>
          ${isActive ? `<span class="badge completed">${escapeHtml(i18n('profile_active'))}</span>` : ''}
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:6px">${escapeHtml(sub)}</div>
        <div style="margin-top:10px;display:flex;gap:8px;align-items:center">
          <button type="button" class="${btnCls}" data-profile-id="${escapeHtml(p.id)}" data-profile-active="${isActive ? '1' : '0'}">${escapeHtml(btnTxt)}</button>
          <span class="profile-msg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
        </div>
      </div>`;
    }).join('');
    grid.querySelectorAll('button[data-profile-id]').forEach(btn => {
      btn.addEventListener('click', () => {
        const pid = btn.getAttribute('data-profile-id') || '';
        const isAct = btn.getAttribute('data-profile-active') === '1';
        const msg = btn.parentElement ? btn.parentElement.querySelector('.profile-msg') : null;
        if (isAct) {
          stopStrataProfile(btn, msg);
        } else {
          launchStrataProfile(pid, btn, msg);
        }
      });
    });
  } catch (e) {}
}

let strataLaunchPoll = null;

function clearStrataLaunchPoll() {
  if (strataLaunchPoll !== null) {
    clearTimeout(strataLaunchPoll);
    strataLaunchPoll = null;
  }
}

async function launchStrataProfile(profileId, btn, msg) {
  clearStrataLaunchPoll();
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('profile_starting');
  try {
    const r = await fetch(API_BASE + '/v1/strata/launch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ profile_id: profileId })
    });
    if (r.status === 202 || r.ok) {
      await refreshModels();
      // Poll briefly with chained setTimeout until Strata HTTP endpoint answers on managed port.
      let tries = 0;
      const pollOnce = async () => {
        tries += 1;
        try {
          const mr = await fetch(API_BASE + '/v1/models');
          if (mr.ok) {
            const md = await mr.json();
            const se = Array.isArray(md.data) ? md.data.find(x => x && x.id === 'strata-llm') : null;
            if (se && se.status === 'attached') {
              strataLaunchPoll = null;
              await refreshModels();
              return;
            }
          }
        } catch (e) {}
        if (tries < 30 && strataLaunchPoll !== null) {
          strataLaunchPoll = setTimeout(pollOnce, 2000);
        } else {
          strataLaunchPoll = null;
        }
      };
      strataLaunchPoll = setTimeout(pollOnce, 2000);
    } else if (msg) {
      let detail = '';
      try {
        const errBody = await r.json();
        if (errBody && typeof errBody.error === 'string' && errBody.error) detail = ` (${errBody.error})`;
      } catch (e) {}
      msg.textContent = i18n('profile_error') + detail;
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('profile_error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function stopStrataProfile(btn, msg) {
  clearStrataLaunchPoll();
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(API_BASE + '/v1/strata/stop', { method: 'POST' });
    if (r.ok) {
      await refreshModels();
    } else if (msg) {
      msg.textContent = i18n('profile_error');
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('profile_error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function refreshCatalog() {
  const grid = document.getElementById('catalogGrid');
  if (!grid) return;
  try {
    const r = await fetch(API_BASE + '/v1/catalog');
    if (!r.ok) return;
    const data = await r.json();
    const list = Array.isArray(data.data) ? data.data : [];
    grid.innerHTML = list.map(m => {
      const gib = m.estimated_bytes ? (m.estimated_bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GiB' : '—';
      const fitsCls = m.fits_in_vram ? 'completed' : '';
      const fitsTxt = m.status === 'planned_phase4' ? i18n('st_coming_soon') : (m.fits_in_vram ? i18n('fits_yes') : i18n('fits_no'));
      const installed = m.status === 'installed';
      const stTxt = installed ? i18n('cat_installed') : (m.status === 'planned_phase4' ? i18n('st_coming_soon') : i18n('cat_not_installed'));
      const dlLabel = m.estimated_bytes ? `${i18n('cat_download')} · ${gib}` : i18n('cat_download');
      const actions = installed ? '' : `<div style="margin-top:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <button type="button" class="pill-btn active" data-cat-dl="${escapeHtml(m.id)}">${escapeHtml(dlLabel)}</button>
        <button type="button" class="pill-btn" data-cat-imp="${escapeHtml(m.id)}">${escapeHtml(i18n('cat_import'))}</button>
        <span data-cat-msg="${escapeHtml(m.id)}" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
      </div>`;
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <h3>${escapeHtml(m.id)}</h3>
          <span class="badge ${fitsCls}">${escapeHtml(fitsTxt)}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:8px">${escapeHtml(m.kind)} · ${escapeHtml(m.quant || '')} · ${escapeHtml(gib)} · ${escapeHtml(stTxt)}</div>
        ${actions}
      </div>`;
    }).join('');
    grid.querySelectorAll('button[data-cat-dl]').forEach(btn => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.catDl;
        const msg = grid.querySelector(`span[data-cat-msg="${CSS.escape(id)}"]`);
        downloadCatalogModel(id, btn, msg);
      });
    });
    grid.querySelectorAll('button[data-cat-imp]').forEach(btn => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.catImp;
        const msg = grid.querySelector(`span[data-cat-msg="${CSS.escape(id)}"]`);
        importCatalogModel(id, btn, msg);
      });
    });
  } catch (e) {}
}

async function downloadCatalogModel(id, btn, msg) {
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('cat_downloading');
  try {
    const r = await fetch(API_BASE + '/v1/models/download', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ id })
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok || !body.id) {
      const detail = (body && typeof body.error === 'string') ? ` (${body.error})` : '';
      if (msg) msg.textContent = i18n('cat_download_err') + detail;
      if (btn) btn.disabled = false;
      return;
    }
    const jobId = body.id;
    let failCount = 0;
    const MAX_FAILS = 5;
    const pollOnce = async () => {
      try {
        const jr = await fetch(API_BASE + '/v1/jobs/' + encodeURIComponent(jobId));
        if (!jr.ok) throw new Error('HTTP ' + jr.status);
        const j = await jr.json();
        failCount = 0;
        if (j.status === 'completed') {
          if (msg) msg.textContent = i18n('cat_download_done');
          await refreshModels();
          return;
        }
        if (j.status === 'failed' || j.status === 'rejected') {
          const detail = (j && typeof j.message === 'string' && j.message) ? ` (${j.message})` : '';
          if (msg) msg.textContent = i18n('cat_download_err') + detail;
          if (btn) btn.disabled = false;
          return;
        }
      } catch (e) {
        failCount += 1;
        if (failCount >= MAX_FAILS) {
          if (msg) msg.textContent = i18n('cat_download_err');
          if (btn) btn.disabled = false;
          return;
        }
      }
      setTimeout(pollOnce, 2000);
    };
    setTimeout(pollOnce, 1500);
  } catch (e) {
    if (msg) msg.textContent = i18n('cat_download_err');
    if (btn) btn.disabled = false;
  }
}

async function importCatalogModel(id, btn, msg) {
  const localPath = window.prompt(i18n('cat_import_prompt'), '');
  if (!localPath || !localPath.trim()) return;
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(API_BASE + '/v1/models/import', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ id, path: localPath.trim() })
    });
    const body = await r.json().catch(() => ({}));
    if (r.ok) {
      if (msg) msg.textContent = i18n('cat_import_done');
      await refreshModels();
    } else {
      const detail = (body && typeof body.error === 'string') ? ` (${body.error})` : '';
      if (msg) msg.textContent = i18n('cat_import_err') + detail;
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('cat_import_err');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function connectStrata() {
  const btn = document.getElementById('strataConnectBtn');
  const msg = document.getElementById('strataActionMsg');
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('strata_connecting');
  try {
    const r = await fetch(API_BASE + '/v1/strata/connect', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}'
    });
    if (r.ok && r.status === 200) {
      await refreshModels();
    } else if (r.status === 503) {
      if (msg) msg.textContent = i18n('strata_desc_binary');
    } else {
      if (msg) msg.textContent = i18n('strata_not_found');
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('strata_not_found');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function refreshTasks() {
  try {
    const r = await fetch(API_BASE + '/v1/jobs');
    const data = await r.json();
    const body = document.getElementById('tasksBody');
    body.innerHTML = '';
    const jobs = Array.isArray(data.jobs) ? data.jobs : [];
    if (!jobs.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 7;
      td.style.color = 'var(--muted)';
      td.textContent = 'No tasks yet.';
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    jobs.slice().reverse().forEach(j => {
      const tr = document.createElement('tr');
      const cells = [
        '#' + (j.id ?? ''),
        String(j.kind ?? ''),
        String(j.model_id ?? ''),
        String(j.gpu_index ?? ''),
      ];
      cells.forEach(val => {
        const td = document.createElement('td');
        td.textContent = val;
        tr.appendChild(td);
      });
      const tdStatus = document.createElement('td');
      const badge = document.createElement('span');
      const st = String(j.status ?? 'unknown');
      badge.className = 'badge ' + st.replace(/[^a-z_-]/gi, '');
      badge.textContent = st;
      tdStatus.appendChild(badge);
      tr.appendChild(tdStatus);

      const tdTime = document.createElement('td');
      const ms = Number(j.elapsed_ms);
      tdTime.textContent = (Number.isFinite(ms) && ms > 0) ? (ms / 1000).toFixed(2) + 's' : '—';
      tr.appendChild(tdTime);

      const tdMsg = document.createElement('td');
      tdMsg.textContent = String(j.message ?? '');
      tr.appendChild(tdMsg);

      body.appendChild(tr);
    });
  } catch (e) {}
}

function bindEvents() {
  const on = (id, ev, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(ev, fn);
    else console.warn('[Felsic] bindEvents: missing element #' + id);
  };
  on('brandHome', 'click', e => { e.preventDefault(); showView('home'); });
  on('closeSbBtn', 'click', toggleSidebar);
  on('openSbBtn', 'click', toggleSidebar);
  on('newSessionBtn', 'click', newSession);
  on('sbGpuCard', 'click', () => showView('monitor'));
  on('expertSwitch', 'click', toggleExpertMode);
  on('gpuModePill', 'click', toggleGpuMode);
  on('monitorModeBtn', 'click', toggleGpuMode);
  on('advBtn', 'click', toggleAdv);
  on('promptInput', 'keydown', onComposerKey);
  on('pillImage', 'click', () => setTaskMode('image'));
  on('pillVideo', 'click', () => setTaskMode('video'));
  on('pillChat', 'click', () => setTaskMode('chat'));
  document.querySelectorAll('#imageModelSwitch .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.imgModel;
      if (next !== 'klein-9b' && next !== 'h3-image') return;
      selectedImageModel = next;
      try { localStorage.setItem(IMG_MODEL_KEY, selectedImageModel); } catch (e) {}
      applyImageModelDefaults();
      document.querySelectorAll('#imageModelSwitch .seg-btn').forEach(b => {
        const act = b.dataset.imgModel === selectedImageModel;
        b.classList.toggle('active', act);
        b.setAttribute('aria-pressed', act ? 'true' : 'false');
      });
      if (taskMode === 'image') {
        document.getElementById('modelTitle').textContent = selectedImageModel === 'h3-image' ? 'H3 Image' : 'Klein 9B';
        updateModelSub();
        updateModelChip();
      }
    });
  });
  on('attachImgBtn', 'click', () => {
    const input = document.getElementById('imgFileInput');
    if (input) input.click();
  });
  on('imgFileInput', 'change', e => {
    const f = e.target && e.target.files ? e.target.files[0] : null;
    handleAttachFile(f);
  });
  on('presetSelect', 'change', applyPreset);
  on('chatModelSelect', 'change', () => {
    const cmSel = document.getElementById('chatModelSelect');
    if (!cmSel || !cmSel.value) return;
    selectedChatModel = cmSel.value;
    try { localStorage.setItem(CHAT_MODEL_KEY, selectedChatModel); } catch (e) {}
    if (taskMode === 'chat') {
      document.getElementById('modelTitle').textContent = selectedChatModel;
    }
  });
  on('sendBtn', 'click', submitPrompt);
  on('langSelect', 'change', e => applyLanguage(e.target.value));
  document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
    btn.addEventListener('click', () => showView(btn.dataset.view));
  });
  document.querySelectorAll('img[data-logo]').forEach(img => {
    img.addEventListener('error', () => { img.style.display = 'none'; });
    if (img.complete && img.naturalWidth === 0) img.style.display = 'none';
  });
  const submitAuth = async () => {
    const inp = document.getElementById('authTokenInput');
    const tok = inp ? inp.value.trim() : '';
    if (!tok) { showAuthOverlay(i18n('auth_invalid')); return; }
    apiToken = tok;
    try {
      const r = await fetch(API_BASE + '/v1/models');
      if (r.ok) {
        try { localStorage.setItem(TOKEN_KEY, tok); } catch (e) {}
        const ov = document.getElementById('authOverlay');
        if (ov) ov.classList.add('hidden');
        refreshGpus();
        refreshModels();
      } else {
        apiToken = '';
        showAuthOverlay(i18n('auth_invalid'));
      }
    } catch (e) {
      apiToken = '';
      showAuthOverlay(i18n('auth_invalid'));
    }
  };
  on('authSubmitBtn', 'click', submitAuth);
  on('authTokenInput', 'keydown', e => { if (e.key === 'Enter') submitAuth(); });
  on('stream', 'click', e => {
    const btn = e.target && e.target.closest ? e.target.closest('.code-copy') : null;
    if (!btn) return;
    const card = btn.closest('.code-card');
    const codeEl = card ? card.querySelector('pre code') : null;
    const rawCode = codeEl ? codeEl.textContent : '';
    const markCopied = () => {
      btn.classList.add('copied');
      btn.textContent = i18n('code_copied');
      if (btn._copyTimer) clearTimeout(btn._copyTimer);
      btn._copyTimer = setTimeout(() => {
        btn.classList.remove('copied');
        btn.textContent = i18n('code_copy');
      }, 1800);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(rawCode).then(markCopied).catch(() => {
        if (copyTextFallback(rawCode)) markCopied();
      });
    } else if (copyTextFallback(rawCode)) {
      markCopied();
    }
  });
  if (window.innerWidth <= 768) {
    const sb = document.getElementById('sidebar');
    const ob = document.getElementById('openSbBtn');
    if (sb && !sb.classList.contains('collapsed')) {
      sb.classList.add('collapsed');
      if (ob) ob.style.display = 'inline-flex';
    }
  }
  document.addEventListener('click', (e) => {
    if (window.innerWidth > 768) return;
    const sb = document.getElementById('sidebar');
    if (!sb || sb.classList.contains('collapsed')) return;
    const ob = document.getElementById('openSbBtn');
    if (sb.contains(e.target) || (ob && ob.contains(e.target))) return;
    toggleSidebar();
  });
}

bindEvents();
loadState();
let initLang = 'en';
try {
  const saved = localStorage.getItem(LANG_KEY);
  if (saved && I18N[saved]) initLang = saved;
  else {
    const nav = (navigator.language || 'en').slice(0, 2).toLowerCase();
    if (I18N[nav]) initLang = nav;
  }
} catch (e) {}
applyLanguage(initLang);
refreshGpus();
refreshModels();
setInterval(refreshGpus, 3000);
