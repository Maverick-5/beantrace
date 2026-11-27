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
