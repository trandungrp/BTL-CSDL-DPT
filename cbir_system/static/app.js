const TOP_K = 5;
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_BYTES = 12 * 1024 * 1024;

const $ = (selector) => document.querySelector(selector);
const form = $('#search-form');
const input = $('#image-input');
const dropzone = $('#dropzone');
const preview = $('#preview');
const fileName = $('#file-name');
const changeButton = $('#change-button');
const submitButton = $('#submit-button');
const errorMessage = $('#error-message');
const resultsSection = $('#results-section');
const resultsGrid = $('#results-grid');
const resultMeta = $('#result-meta');

let currentFile = null;
let previewUrl = null;
let searching = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(message) {
  errorMessage.textContent = message;
}

function prettyName(name) {
  return (name || '').replaceAll('_', ' ');
}

function setImage(file) {
  if (!file) return;
  if (!ALLOWED_TYPES.includes(file.type)) {
    showError('Định dạng ảnh chưa được hỗ trợ. Hãy dùng JPG, PNG hoặc WebP.');
    input.value = '';
    return;
  }
  if (file.size > MAX_BYTES) {
    showError('Ảnh quá lớn. Dung lượng tối đa là 12 MB.');
    input.value = '';
    return;
  }
  showError('');
  currentFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  dropzone.classList.add('has-image');
  fileName.textContent = file.name || 'Ảnh đã dán';
  changeButton.hidden = false;
  submitButton.disabled = false;
  search();
}

input.addEventListener('change', () => {
  setImage(input.files[0]);
  input.value = ''; // cho phép chọn lại cùng một tệp
});
changeButton.addEventListener('click', () => input.click());

for (const name of ['dragenter', 'dragover']) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.add('dragging');
  });
}
for (const name of ['dragleave', 'drop']) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.remove('dragging');
  });
}
dropzone.addEventListener('drop', (event) => setImage(event.dataTransfer.files[0]));

document.addEventListener('paste', (event) => {
  const item = [...(event.clipboardData?.items || [])].find((i) => i.kind === 'file');
  if (item) setImage(item.getAsFile());
});

form.addEventListener('submit', (event) => {
  event.preventDefault();
  search();
});

function skeleton() {
  const cards = [el('article', 'card query-card is-skeleton')];
  for (let i = 1; i <= TOP_K; i += 1) {
    cards.push(el('article', `card result-card rank-${i} is-skeleton`));
  }
  return cards;
}

function queryCard() {
  const card = el('article', 'card query-card');
  const media = el('div', 'card-media');
  const image = el('img');
  image.src = previewUrl;
  image.alt = 'Ảnh truy vấn';
  media.append(image, el('span', 'badge badge-query', 'Ảnh của bạn'));
  const info = el('div', 'card-info');
  info.append(el('h3', '', 'Ảnh truy vấn'), el('p', 'muted', currentFile?.name || 'Ảnh đã dán'));
  card.append(media, info);
  return card;
}

function resultCard(match, index) {
  const card = el('article', `card result-card rank-${match.rank}`);
  card.style.setProperty('--i', index);

  const media = el('div', 'card-media');
  const image = el('img');
  image.src = match.image_url;
  image.alt = prettyName(match.name);
  image.loading = 'lazy';
  media.append(image, el('span', 'badge', `#${match.rank}`));
  if (match.rank === 1) media.append(el('span', 'badge badge-best', 'Giống nhất'));

  const info = el('div', 'card-info');
  const title = el('h3', '', prettyName(match.name));
  const category = prettyName(match.category);
  const sub = el('p', 'muted', [category && category[0].toUpperCase() + category.slice(1), match.id]
    .filter(Boolean).join(' · '));

  const score = el('div', 'score');
  const label = el('div', 'score-label');
  label.append(el('span', '', 'Độ tương đồng'), el('strong', '', `${match.similarity}%`));
  const bar = el('div', 'score-bar');
  const fill = el('span');
  fill.style.setProperty('--w', `${match.similarity}%`);
  bar.append(fill);
  score.append(label, bar, el('span', 'distance', `Khoảng cách ${match.distance.toFixed(4)}`));

  info.append(title, sub, score);
  card.append(media, info);
  return card;
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return {};
  }
}

async function search() {
  if (searching) return;
  if (!currentFile) {
    showError('Vui lòng chọn một ảnh món ăn trước khi tìm kiếm.');
    return;
  }
  searching = true;
  showError('');
  submitButton.disabled = true;
  dropzone.classList.add('scanning');
  resultsSection.hidden = false;
  resultsSection.classList.add('loading');
  resultMeta.textContent = 'Đang so sánh với thư viện…';
  resultsGrid.replaceChildren(...skeleton());
  resultsSection.scrollIntoView({behavior: 'smooth', block: 'start'});

  const payload = new FormData();
  payload.append('image', currentFile, currentFile.name || 'pasted.png');

  try {
    const response = await fetch('/api/search', {method: 'POST', body: payload});
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error || `Máy chủ báo lỗi (${response.status}). Vui lòng thử lại.`);
    resultsGrid.replaceChildren(queryCard(), ...data.matches.map(resultCard));
    resultMeta.textContent = `${data.matches.length} ảnh · ${data.elapsed_ms} ms`;
  } catch (error) {
    resultsSection.hidden = true;
    showError(error instanceof TypeError
      ? 'Không kết nối được tới máy chủ. Hãy kiểm tra ứng dụng đang chạy.'
      : error.message);
  } finally {
    searching = false;
    submitButton.disabled = false;
    dropzone.classList.remove('scanning');
    resultsSection.classList.remove('loading');
  }
}
