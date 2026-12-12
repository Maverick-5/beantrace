// Keep searches on this device. The URL fragment restores the view after opening a lot.
const openLot = document.getElementById('open-lot');
if (openLot && typeof HTMLDialogElement !== 'undefined') {
  const dialog = document.createElement('dialog');
  dialog.setAttribute('aria-labelledby', 'lot-title');
  document.body.append(dialog);
  dialog.append(document.getElementById('lot-form'));
  const cancel = document.getElementById('cancel');
  cancel.hidden = openLot.hidden = false;
  cancel.addEventListener('click', () => dialog.close());
  openLot.addEventListener('click', () => dialog.showModal());
}

const list = document.getElementById('lots');
if (list) {
  const lines = [...list.children];
  const details = new Map(lines.map(row => [row, JSON.parse(row.dataset.details)]));
  const filters = [...document.querySelectorAll('[data-filter]')];
  const search = document.getElementById('search');
  const grade = document.getElementById('grade');
  const sort = document.getElementById('sort');
  const clear = document.getElementById('clear');
  const download = document.getElementById('export');
  const state = new URLSearchParams(location.hash.slice(1));
  let status = filters.find(f => f.dataset.filter === state.get('status'))?.dataset.filter || 'all';
  search.value = state.get('q') || '';
  grade.value = state.get('grade') || '';
  sort.value = state.get('sort') || 'default';
  if (grade.selectedIndex < 0) grade.selectedIndex = 0;
  if (sort.selectedIndex < 0) sort.selectedIndex = 0;

  function reorder() {
    const sorted = [...lines];
    const date = row => sort.value === 'last' ? row.dataset.last : (details.get(row).received || '');
    if (sort.value === 'name') sorted.sort((a, b) => a.dataset.name.localeCompare(b.dataset.name, undefined, {numeric:true}));
    if (sort.value === 'pending') sorted.sort((a, b) => b.dataset.pending - a.dataset.pending);
    if (['last','received'].includes(sort.value)) sorted.sort((a, b) => date(b).localeCompare(date(a)));
    list.replaceChildren(...sorted);
  }

  function refresh() {
    const query = search.value.trim().toLocaleLowerCase();
    let count = 0;
    for (const row of lines) {
      const {name, harvest, roast, status: tags} = row.dataset;
      const {supplier, origin} = details.get(row);
      const matches = [name, supplier, origin].some(value => value?.toLocaleLowerCase().includes(query));
      const graded = grade.value === 'none' ? !harvest && !roast : !grade.value || [harvest, roast].includes(grade.value);
      row.hidden = !(matches && graded && tags.split(' ').includes(status));
      if (!row.hidden) count++;
    }
    filters.forEach(f => f.setAttribute('aria-pressed', String(f.dataset.filter === status)));
    document.getElementById('result').textContent = count + ' of ' + lines.length + (lines.length === 1 ? ' lot' : ' lots');
    document.querySelector('.no-matches').hidden = count !== 0;
    download.disabled = count === 0;
    clear.hidden = !query && !grade.value && status === 'all' && sort.value === 'default';
    const hash = new URLSearchParams();
    if (query) hash.set('q', search.value);
    if (status !== 'all') hash.set('status', status);
    if (grade.value) hash.set('grade', grade.value);
    if (sort.value !== 'default') hash.set('sort', sort.value);
    history.replaceState(null, '', location.pathname + (hash.toString() ? '#' + hash : ''));
  }

  // Quote every cell and neutralise formula prefixes before spreadsheet import.
  function cell(value) {
    const text = String(value ?? '');
    const prefix = /^\s*[=+@-]|^[\t\r\n]/.test(text) ? "'" : '';
    return '"' + prefix + text.replaceAll('"', '""') + '"';
  }

  download.addEventListener('click', () => {
    const sample = document.body.classList.contains('sample');
    const rows = [['Lot ID','Origin','Supplier','Variety','Process','Weight (kg)','Received','Harvesting','Roasting','Trays','Drafts','Last graded (UTC)']];
    for (const row of list.children) {
      if (row.hidden) continue;
      const {name, harvest, roast, trays, pending, last} = row.dataset;
      const {origin, supplier, variety, process, weight, received} = details.get(row);
      rows.push([name, origin, supplier, variety, process, weight, received, harvest, roast, trays, pending, last]);
    }
    const csv = rows.map(values => values.map(cell).join(',')).join('\r\n');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob(['\uFEFF', csv], {type:'text/csv;charset=utf-8'}));
    link.download = sample ? 'beantrace-sample-lots.csv' : 'beantrace-lots.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  });
  filters.forEach(f => {
    f.disabled = false;
    f.addEventListener('click', () => {
      status = status === f.dataset.filter ? 'all' : f.dataset.filter;
      refresh();
    });
  });
  clear.addEventListener('click', () => {
    status = 'all';
    search.value = grade.value = '';
    sort.value = 'default';
    reorder();
    refresh();
    search.focus();
  });
  search.addEventListener('input', refresh);
  grade.addEventListener('change', refresh);
  sort.addEventListener('change', () => { reorder(); refresh(); });
  document.querySelector('.tools').hidden = document.querySelector('.ledger-foot').hidden = false;
  reorder();
  refresh();
}
