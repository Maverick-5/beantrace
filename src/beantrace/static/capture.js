// Phone capture: take or choose a photo, pick or name a lot, choose the area, then upload.
// The server opens or creates the lot first; the photo then goes to that lot's usual upload route
// (in 1 MiB parts on the hosted app, whose requests are size-limited).
const form = document.getElementById('capture');
const statusLine = document.getElementById('capture-status');
const submit = document.getElementById('capture-submit');
const preview = document.getElementById('capture-preview');
const lotInput = document.getElementById('lot-name');
const lotHint = document.getElementById('lot-hint');
const recent = document.getElementById('recent-lots');
const known = new Set([...document.querySelectorAll('#lot-names option')].map((o) => o.value));
const chunked = form.dataset.chunked === 'true';
const MAX = 16 * 1024 ** 2;
const RECENT_KEY = 'beantrace-recent-lots';
let photo = null;

for (const input of form.querySelectorAll('input[type="file"]')) {
  input.addEventListener('change', () => {
    if (!input.files.length) return;
    photo = input.files[0];
    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(photo);
    preview.hidden = false;
    document.getElementById('shutter-text').textContent = 'Retake photo';
    const size = photo.size < 1024 ** 2 ? `${Math.ceil(photo.size / 1024)} KB` : `${(photo.size / 1024 ** 2).toFixed(1)} MB`;
    document.getElementById('photo-name').textContent = `${photo.name || 'Photo'} · ${size}`;
    statusLine.textContent = '';
  });
}

function showLotHint() {
  const name = lotInput.value.trim();
  if (!name) lotHint.textContent = `${known.size} recorded lot${known.size === 1 ? '' : 's'}. A new ID creates a new lot.`;
  else lotHint.textContent = known.has(name) ? `Adds the photo to recorded lot ${name}.` : `Creates a new lot ${name}.`;
  lotHint.classList.toggle('new-lot', Boolean(name) && !known.has(name));
}
lotInput.addEventListener('input', showLotHint);

function recentLots() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch { return []; }
}
function remember(name) {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify([name, ...recentLots().filter((n) => n !== name)].slice(0, 6))); } catch { /* private mode */ }
}
for (const name of recentLots()) {
  const chip = document.createElement('button');
  chip.type = 'button';
  chip.className = 'lot-chip';
  chip.textContent = name;
  chip.addEventListener('click', () => { lotInput.value = name; showLotHint(); });
  recent.append(chip);
  recent.hidden = false;
}

async function post(url, body, headers) {
  const response = await fetch(url, {method: 'POST', body, headers});
  if (response.ok) return response;
  const reasons = {
    400: 'This photo or lot ID could not be used. Use a JPEG, PNG or WebP photo and a lot ID of up to 100 characters.',
    401: 'Your sign-in expired. Sign in again, then retake the photo.',
    403: 'Your account cannot upload trays, or the page is out of date. Reload it and try again.',
    413: 'This photo is too large. Choose one up to 16 MB.',
  };
  throw new Error(reasons[response.status] || 'The upload stopped. Check the connection and try again.');
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const name = lotInput.value.trim();
  const area = form.elements.area.value;
  if (!photo) { statusLine.textContent = 'Take or choose a photo first.'; return; }
  if (!photo.size || photo.size > MAX) { statusLine.textContent = 'Choose a photo up to 16 MB.'; return; }
  if (!name) { statusLine.textContent = 'Pick a lot or type a new lot ID.'; lotInput.focus(); return; }
  if (!area) { statusLine.textContent = 'Choose Harvesting or Roasting.'; return; }
  submit.disabled = true;
  const csrf = form.elements.csrf.value;
  try {
    statusLine.textContent = known.has(name) ? 'Opening the lot…' : 'Creating the lot…';
    const lotForm = new FormData();
    lotForm.set('csrf', csrf);
    lotForm.set('name', name);
    const {photos} = await (await post(form.action, lotForm)).json();
    const data = new FormData();
    data.set('csrf', csrf);
    data.set('upload_id', form.elements.upload_id.value);
    data.set('area', area);
    if (chunked) {
      const size = 1024 ** 2;
      for (let start = 0; start < photo.size; start += size) {
        statusLine.textContent = `Uploading photo · ${Math.floor(100 * start / photo.size)}%`;
        const url = photos.replace(/\/photos$/, '/parts/') + data.get('upload_id') + '/' + start / size;
        const part = await post(url, photo.slice(start, start + size), {'X-CSRF-Token': csrf});
        data.append('part', (await part.json()).digest);
      }
    } else {
      statusLine.textContent = 'Uploading photo…';
      data.set('photo', photo, photo.name || 'tray.jpg');
    }
    statusLine.textContent = 'Finding beans…';
    const response = await post(photos, data);
    if (!response.redirected) throw new Error('Unable to inspect this photo. Try a JPEG, PNG or WebP.');
    remember(name);
    location.assign(response.url);
  } catch (error) {
    statusLine.textContent = error.message;
    submit.disabled = false;
  }
});
