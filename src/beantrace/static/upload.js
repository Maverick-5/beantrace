const form = document.getElementById('photo').form;
const statusLine = document.getElementById('transfer-status');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = form.elements.photo.files[0];
  if (!file || !file.size || file.size > 16 * 1024 ** 2) {
    statusLine.textContent = 'Choose a photo up to 16 MiB.';
    return;
  }
  const button = form.querySelector('button:not([type="button"])');
  button.disabled = true;
  const size = 1024 ** 2;
  const data = new FormData();
  data.set('csrf', form.elements.csrf.value);
  data.set('upload_id', form.elements.upload_id.value);
  data.set('stage', form.elements.stage ? form.elements.stage.value : 'auto');
  try {
    for (let start = 0; start < file.size; start += size) {
      const index = start / size;
      statusLine.textContent = 'Uploading photo · ' + Math.floor(100 * start / file.size) + '%';
      const url = form.action.replace(/\/photos$/, '/parts/') + data.get('upload_id') + '/' + index;
      const response = await fetch(url, {method:'POST', headers:{'X-CSRF-Token':data.get('csrf')},
        body:file.slice(start, start + size)});
      if (!response.ok) throw new Error('The photo upload stopped. Try again.');
      data.append('part', (await response.json()).digest);
    }
    statusLine.textContent = 'Finding beans…';
    const response = await fetch(form.action, {method:'POST', body:data});
    if (!response.ok || !response.redirected) throw new Error('Unable to inspect this photo. Try a JPEG, PNG or WebP.');
    location.assign(response.url);
  } catch (error) { statusLine.textContent = error.message; button.disabled = false; }
});
