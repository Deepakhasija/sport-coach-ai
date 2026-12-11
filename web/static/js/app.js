// ─── State ─────────────────────────────────────────────────────────

let selectedFile = null;
let sessionId = null;
let pollTimer = null;
let analysisData = null; // store for suggested questions

// ─── DOM refs ─────────────────────────────────────────────────────

const secUpload = document.getElementById('sec-upload');
const secProcessing = document.getElementById('sec-processing');
const secResults = document.getElementById('sec-results');

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const dropPlaceholder = document.getElementById('drop-placeholder');
const dropPreview = document.getElementById('drop-preview');
const previewVideo = document.getElementById('preview-video');
const previewName = document.getElementById('preview-name');
const btnClear = document.getElementById('btn-clear');
const btnAnalyze = document.getElementById('btn-analyze');
const uploadError = document.getElementById('upload-error');

const progressLog = document.getElementById('progress-log');
const progressBar = document.getElementById('progress-bar');
const progressStep = document.getElementById('progress-step');
const progressPct = document.getElementById('progress-pct');
const progressEta = document.getElementById('progress-eta');
const processingError = document.getElementById('processing-error');
const processingErrorMsg = document.getElementById('processing-error-msg');
const btnRetry = document.getElementById('btn-retry');

const resultVideo = document.getElementById('result-video');
const resultSubtitle = document.getElementById('result-subtitle');
const resultAssessment = document.getElementById('result-assessment');
const feedbackList = document.getElementById('feedback-list');
const positiveSection = document.getElementById('positive-section');
const positiveList = document.getElementById('positive-list');
const btnNew = document.getElementById('btn-new');
const btnDownload = document.getElementById('btn-download');
const suggestedQuestions = document.getElementById('suggested-questions');

const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const btnSend = document.getElementById('btn-send');

// ─── Progress mapping ─────────────────────────────────────────────

const PROGRESS_STAGES = {
  'Uploading video...':          { pct: 5,  step: 'Uploading video...' },
  'Processing started...':       { pct: 8,  step: 'Starting pipeline...' },
  'Loading video...':            { pct: 10, step: 'Loading video...' },
  'Extracting frames...':        { pct: 15, step: 'Extracting frames...' },
  'Running pose estimation...':  { pct: 25, step: 'Detecting body pose...' },
  'Analyzing technique with AI': { pct: 40, step: 'AI analyzing technique...',
                                   eta: '~45 seconds remaining' },
  'Detected:':                   { pct: 65, step: 'Analysis complete!' },
  'Found':                       { pct: 68, step: 'Processing results...' },
  'Generating voice narration':  { pct: 72, step: 'Generating voice narration...' },
  'Building coaching video':     { pct: 80, step: 'Building coaching video...' },
  'Encoding video':              { pct: 90, step: 'Encoding final video...',
                                   eta: '~15 seconds remaining' },
  'Analysis complete!':          { pct: 100, step: 'Complete!' },
};

function updateProgressBar(msg) {
  for (const [key, val] of Object.entries(PROGRESS_STAGES)) {
    if (msg.includes(key)) {
      progressBar.style.width = val.pct + '%';
      progressPct.textContent = val.pct + '%';
      progressStep.textContent = val.step;
      if (val.eta) progressEta.textContent = val.eta;
      return;
    }
  }
}

// ─── Upload / Drop ────────────────────────────────────────────────

dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) selectFile(fileInput.files[0]);
});

btnClear.addEventListener('click', (e) => {
  e.stopPropagation();
  clearFile();
});

function showUploadError(msg) {
  uploadError.textContent = msg;
  uploadError.classList.remove('hidden');
}

function hideUploadError() {
  uploadError.classList.add('hidden');
}

function selectFile(file) {
  hideUploadError();

  // Validate type
  const validTypes = ['video/mp4', 'video/quicktime', 'video/webm', 'video/x-msvideo', 'video/avi'];
  const validExts = /\.(mp4|mov|avi|webm|mkv)$/i;
  if (!validTypes.includes(file.type) && !file.name.match(validExts)) {
    showUploadError('Unsupported format. Please use MP4, MOV, WebM, or AVI.');
    return;
  }

  // Validate size
  if (file.size > 100 * 1024 * 1024) {
    showUploadError('File too large. Maximum size is 100 MB.');
    return;
  }
  if (file.size < 10 * 1024) {
    showUploadError('File too small. Please upload a valid video.');
    return;
  }

  selectedFile = file;

  // Check duration via video element
  const tempUrl = URL.createObjectURL(file);
  const tempVid = document.createElement('video');
  tempVid.preload = 'metadata';
  tempVid.onloadedmetadata = () => {
    URL.revokeObjectURL(tempUrl);
    if (tempVid.duration < 3) {
      showUploadError('Video too short. Minimum 5 seconds.');
      selectedFile = null;
      return;
    }
    if (tempVid.duration > 65) {
      showUploadError('Video too long. Maximum 60 seconds.');
      selectedFile = null;
      return;
    }
    // All good — show preview
    previewVideo.src = URL.createObjectURL(file);
    const dur = tempVid.duration.toFixed(1);
    previewName.textContent = `${file.name} — ${(file.size / 1024 / 1024).toFixed(1)} MB, ${dur}s`;
    dropPlaceholder.classList.add('hidden');
    dropPreview.classList.remove('hidden');
    btnAnalyze.disabled = false;
  };
  tempVid.onerror = () => {
    showUploadError('Could not read video file. It may be corrupted.');
    selectedFile = null;
  };
  tempVid.src = tempUrl;
}

function clearFile() {
  selectedFile = null;
  previewVideo.src = '';
  fileInput.value = '';
  dropPlaceholder.classList.remove('hidden');
  dropPreview.classList.add('hidden');
  btnAnalyze.disabled = true;
  hideUploadError();
}

// ─── Analyze ──────────────────────────────────────────────────────

btnAnalyze.addEventListener('click', startAnalysis);

async function startAnalysis() {
  if (!selectedFile) return;

  const sport = document.querySelector('input[name="sport"]:checked').value;

  showSection('processing');
  progressLog.innerHTML = '';
  progressBar.style.width = '0%';
  progressPct.textContent = '0%';
  progressStep.textContent = 'Starting...';
  progressEta.textContent = 'Estimated time: ~90 seconds';
  processingError.classList.add('hidden');
  addProgress('Uploading video...');
  updateProgressBar('Uploading video...');

  const formData = new FormData();
  formData.append('video', selectedFile);
  formData.append('sport', sport);

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.error) {
      showProcessingError(data.error);
      return;
    }

    sessionId = data.session_id;
    addProgress('Processing started...');
    updateProgressBar('Processing started...');
    startPolling();
  } catch (err) {
    showProcessingError(`Upload failed: ${err.message}. Check your connection and try again.`);
  }
}

function showProcessingError(msg) {
  processingError.classList.remove('hidden');
  processingErrorMsg.textContent = msg;
}

function startPolling() {
  pollTimer = setInterval(pollStatus, 2000);
}

let lastProgressCount = 0;

async function pollStatus() {
  if (!sessionId) return;

  try {
    const res = await fetch(`/api/status/${sessionId}`);
    const data = await res.json();

    const msgs = data.progress || [];
    for (let i = lastProgressCount; i < msgs.length; i++) {
      addProgress(msgs[i]);
      updateProgressBar(msgs[i]);
    }
    lastProgressCount = msgs.length;

    if (data.status === 'complete') {
      clearInterval(pollTimer);
      progressBar.style.width = '100%';
      progressPct.textContent = '100%';
      progressStep.textContent = 'Complete!';
      progressEta.textContent = '';
      addProgress('Done! Loading results...');
      await loadResults();
    } else if (data.status === 'error') {
      clearInterval(pollTimer);
      showProcessingError(data.error || 'Something went wrong. Please try again.');
    }
  } catch (err) {
    // Ignore transient fetch errors during polling
  }
}

function addProgress(msg) {
  const div = document.createElement('div');
  div.className = 'flex items-start gap-2';
  const isError = msg.toLowerCase().startsWith('error');
  div.innerHTML = `
    <span class="${isError ? 'text-red-400' : 'text-cyan-400'} mt-0.5">›</span>
    <span class="${isError ? 'text-red-300' : ''}">${msg}</span>
  `;
  progressLog.appendChild(div);
  progressLog.scrollTop = progressLog.scrollHeight;
}

// ─── Results ──────────────────────────────────────────────────────

async function loadResults() {
  try {
    const res = await fetch(`/api/results/${sessionId}`);
    const data = await res.json();

    if (data.error) {
      addProgress(`Error loading results: ${data.error}`);
      return;
    }

    analysisData = data.analysis;
    renderResults(data);
    showSection('results');
  } catch (err) {
    addProgress(`Failed to load results: ${err.message}`);
  }
}

function renderResults(data) {
  const analysis = data.analysis || {};

  // Subtitle
  const sport = (analysis.sport || 'Unknown').replace(/^\w/, c => c.toUpperCase());
  const technique = analysis.technique || 'Unknown';
  resultSubtitle.textContent = `${sport} — ${technique}`;

  // Video + download
  const videoUrl = data.video_url;
  resultVideo.src = videoUrl;
  btnDownload.href = videoUrl;
  btnDownload.download = `sportcoach_${sport.toLowerCase()}_${technique.replace(/\s+/g, '_').toLowerCase()}.mp4`;

  // Assessment
  resultAssessment.textContent = analysis.overall_assessment || '';

  // Feedback cards
  feedbackList.innerHTML = '';
  const sevOrder = { high: 0, medium: 1, low: 2 };
  const feedback = (analysis.feedback || []).sort((a, b) =>
    (sevOrder[a.severity] || 3) - (sevOrder[b.severity] || 3)
  );

  feedback.forEach((item) => {
    const sevClass = `severity-${item.severity}`;
    const sevLabel = { high: '🔴 High', medium: '🟡 Medium', low: '🟢 Minor' }[item.severity] || item.severity;
    const bodyPart = (item.body_part || '').replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

    const card = document.createElement('div');
    card.className = 'bg-gray-900 rounded-lg p-4';
    card.innerHTML = `
      <div class="flex items-center justify-between mb-2">
        <span class="font-medium text-sm">${bodyPart}</span>
        <span class="text-xs ${sevClass} font-semibold">${sevLabel}</span>
      </div>
      <p class="text-sm text-gray-300 mb-2">${item.issue || ''}</p>
      <p class="text-sm text-green-400">💡 ${item.suggestion || ''}</p>
      ${item.ideal_angle_range ? `<p class="text-xs text-gray-500 mt-1">Target angle: ${item.ideal_angle_range[0]}° – ${item.ideal_angle_range[1]}°</p>` : ''}
    `;
    feedbackList.appendChild(card);
  });

  // Positive points
  const positives = analysis.positive_points || [];
  if (positives.length > 0) {
    positiveSection.classList.remove('hidden');
    positiveList.innerHTML = '';
    positives.forEach((p) => {
      const li = document.createElement('li');
      li.textContent = p;
      positiveList.appendChild(li);
    });
  }

  // Suggested questions based on actual feedback
  renderSuggestedQuestions(analysis);
}

function renderSuggestedQuestions(analysis) {
  suggestedQuestions.innerHTML = '';

  const questions = [];

  // Generate contextual suggestions from the feedback
  const feedback = analysis.feedback || [];
  if (feedback.length > 0) {
    const topItem = feedback.sort((a, b) => {
      const r = { high: 3, medium: 2, low: 1 };
      return (r[b.severity] || 0) - (r[a.severity] || 0);
    })[0];
    const body = (topItem.body_part || '').replace(/_/g, ' ');
    questions.push(`What drills can fix my ${body}?`);
  }

  questions.push(`What should I focus on first?`);

  const technique = analysis.technique || '';
  if (technique) {
    questions.push(`How do pros do the ${technique}?`);
  }

  questions.push('Give me a 2-week practice plan');

  questions.forEach(q => {
    const btn = document.createElement('button');
    btn.className = 'suggested-q text-xs bg-gray-800 border border-gray-700 rounded-full px-3 py-1.5 text-gray-300 cursor-pointer';
    btn.textContent = q;
    btn.addEventListener('click', () => {
      chatInput.value = q;
      suggestedQuestions.classList.add('hidden');
      sendChat();
    });
    suggestedQuestions.appendChild(btn);
  });
}

// ─── Chat ─────────────────────────────────────────────────────────

btnSend.addEventListener('click', sendChat);
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  }
});

async function sendChat() {
  const msg = chatInput.value.trim();
  if (!msg || !sessionId) return;

  chatInput.value = '';
  suggestedQuestions.classList.add('hidden');
  appendChat('user', msg);

  const typingId = appendChat('ai', '<span class="text-gray-500 italic">Thinking...</span>');

  try {
    const res = await fetch(`/api/chat/${sessionId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg }),
    });
    const data = await res.json();

    // Format markdown-ish bold text
    let reply = data.reply || data.error || 'No response';
    reply = reply.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    document.getElementById(typingId).innerHTML = reply;
  } catch (err) {
    document.getElementById(typingId).innerHTML = `<span class="text-red-400">Error: ${err.message}</span>`;
  }
}

function appendChat(role, html) {
  const div = document.createElement('div');
  const bubbleClass = role === 'user' ? 'chat-bubble-user ml-4 sm:ml-8' : 'chat-bubble-ai mr-4 sm:mr-8';
  const id = `chat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  div.className = `${bubbleClass} rounded-lg px-4 py-3 text-sm text-gray-200`;
  div.innerHTML = `<span id="${id}">${html}</span>`;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return id;
}

// ─── Navigation ───────────────────────────────────────────────────

btnNew.addEventListener('click', resetToUpload);
btnRetry.addEventListener('click', resetToUpload);

function resetToUpload() {
  clearFile();
  sessionId = null;
  analysisData = null;
  lastProgressCount = 0;
  if (pollTimer) clearInterval(pollTimer);
  showSection('upload');
}

function showSection(name) {
  secUpload.classList.add('hidden');
  secProcessing.classList.add('hidden');
  secResults.classList.add('hidden');

  const sec = { upload: secUpload, processing: secProcessing, results: secResults }[name];
  if (sec) {
    sec.classList.remove('hidden');
    sec.classList.add('fade-in');
  }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
