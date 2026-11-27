// Bean labels are optional. Once the inspector opts in (or changes a bean), every crop and the missed count are required.
const toggle = document.getElementById('label-beans');
if (toggle) {
  const selects = toggle.form.querySelectorAll('#beans select');
  const fields = [...selects, toggle.form.elements.missed];
  const sync = () => fields.forEach((field) => { field.required = toggle.checked; });
  const optIn = () => { toggle.checked = true; sync(); };
  toggle.addEventListener('change', sync);
  selects.forEach((select) => select.addEventListener('change', optIn));
  toggle.form.elements.missed.addEventListener('input', optIn);
  sync();
}

// The model's lot label starts selected. Choosing another one asks for the reviewer's own assessment.
const lotGrade = document.querySelector('.lot-grade[data-model]');
if (lotGrade) {
  const model = lotGrade.dataset.model;
  const note = lotGrade.form.elements.note;
  const button = document.getElementById('save-review');
  const syncGrade = () => {
    const chosen = lotGrade.form.elements.quality.value;
    const changed = chosen && chosen !== model;
    note.required = changed;
    button.textContent = changed ? `Change to ${chosen} and save` : `Confirm ${model} and save`;
  };
  lotGrade.querySelectorAll('input[name="quality"]').forEach((input) => input.addEventListener('change', syncGrade));
  syncGrade();
}
