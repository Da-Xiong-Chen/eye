const $ = id => document.getElementById(id);
const names = { disk: '視盤', cup: '視杯' };
let originalUrl = null;

function show(text, isError = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', isError);
}

async function analyze(file) {
  const buttons = document.querySelectorAll('button');
  buttons.forEach(b => { b.disabled = true; });
  $('result').hidden = true;
  show('辨識中…');
  try {
    const body = new FormData();
    body.append('file', file);
    const response = await fetch('/analyze', { method: 'POST', body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || '辨識失敗，請稍後再試。');
    if (originalUrl) URL.revokeObjectURL(originalUrl);
    originalUrl = URL.createObjectURL(file);
    $('original').src = originalUrl;
    $('output').src = data.image;
    $('result').hidden = false;
    show(data.detections.length
      ? '找到 ' + data.detections.map(d => `${names[d.type]}（信心分數 ${d.confidence.toFixed(2)}）`).join('、') + '。'
      : '這張圖片沒有找到視盤或視杯。');
  } catch (error) {
    show(error instanceof TypeError ? '連線失敗，請稍後再試。' : error.message, true);
  } finally {
    buttons.forEach(b => { b.disabled = false; });
  }
}

$('form').addEventListener('submit', event => {
  event.preventDefault();
  const file = $('file').files[0];
  if (file) analyze(file); else show('請先選擇一張圖片。', true);
});
document.querySelectorAll('.sample').forEach(button => button.addEventListener('click', async () => {
  try {
    const blob = await (await fetch(button.dataset.src)).blob();
    analyze(new File([blob], 'sample.jpg', { type: 'image/jpeg' }));
  } catch { show('範例載入失敗，請重新整理頁面。', true); }
}));
