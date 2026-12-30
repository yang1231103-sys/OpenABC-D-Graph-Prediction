const chartData = {
  set1: [
    { label: 'Operation Only', value: 0.930270, tone: 'normal' },
    { label: 'Graph + Operation', value: 0.864296, tone: 'normal' }
  ],
  set2: [
    { label: 'Operation Only', value: 0.823284, tone: 'normal' },
    { label: 'Raw Graph + Operation', value: 1.056503, tone: 'gold' }
  ],
  normalized: [
    { label: 'Operation Only', value: 0.823284, tone: 'normal' },
    { label: 'Raw Graph + Operation', value: 1.056503, tone: 'gold' },
    { label: 'Normalized Graph + Operation', value: 1.025593, tone: 'gold' }
  ]
};

function renderBars(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const max = Math.max(...items.map(d => d.value));
  container.innerHTML = items.map(item => {
    const width = (item.value / max) * 100;
    const tone = item.tone === 'gold' ? 'gold' : '';
    return `<div class="bar-row">
      <span class="bar-label">${item.label}</span>
      <div class="bar-track" aria-label="${item.label} RMSE ${item.value.toFixed(4)}">
        <div class="bar-fill ${tone}" style="width:${width.toFixed(1)}%"></div>
      </div>
      <span class="bar-value">${item.value.toFixed(4)}</span>
    </div>`;
  }).join('');
}

renderBars('chart-set1', chartData.set1);
renderBars('chart-set2', chartData.set2);
renderBars('chart-normalized', chartData.normalized);

const tabButtons = document.querySelectorAll('.tab-button');
const tabPanels = document.querySelectorAll('.tab-panel');
tabButtons.forEach(button => {
  button.addEventListener('click', () => {
    const selected = button.dataset.tab;
    tabButtons.forEach(btn => {
      const active = btn === button;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    tabPanels.forEach(panel => {
      const active = panel.id === `panel-${selected}`;
      panel.hidden = !active;
      panel.classList.toggle('active', active);
    });
  });
});

const menuToggle = document.getElementById('menuToggle');
const mainNav = document.getElementById('mainNav');
menuToggle?.addEventListener('click', () => {
  const isOpen = mainNav.classList.toggle('menu-open');
  menuToggle.setAttribute('aria-expanded', String(isOpen));
  menuToggle.textContent = isOpen ? '×' : '☰';
});
mainNav?.querySelectorAll('a').forEach(link => {
  link.addEventListener('click', () => {
    mainNav.classList.remove('menu-open');
    menuToggle?.setAttribute('aria-expanded', 'false');
    if (menuToggle) menuToggle.textContent = '☰';
  });
});
