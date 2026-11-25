const filter = document.getElementById('lot-filter');
const search = document.getElementById('search-lots');
const rows = Array.from(document.querySelectorAll('#lot-list .row'));
const status = document.getElementById('filter-status');

function filterLots() {
  const query = search.value.trim().toLocaleLowerCase();
  let matches = 0;
  for (const row of rows) {
    row.hidden = !row.querySelector('strong').textContent.toLocaleLowerCase().includes(query);
    if (!row.hidden) matches++;
  }
  if (!query) status.textContent = '';
  else if (!matches) status.textContent = 'No matching lots. Try another lot ID.';
  else status.textContent = matches + (matches === 1 ? ' matching lot.' : ' matching lots.');
}

filter.hidden = false;
search.addEventListener('input', filterLots);
filterLots();
