const textInput = document.getElementById('textInput');
const submitText = document.getElementById('submitText');
const micButton = document.getElementById('micButton');
const micAnimation = document.getElementById('micAnimation');
const resultDiv = document.getElementById('result');

let mediaRecorder;
let audioChunks = [];
let recording = false;

// --------------------
// HELPER: Detect if device is mobile
// --------------------
function isMobileDevice() {
  return window.innerWidth <= 767 ||
         /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
}

// --------------------
// HELPER: Format profanity badge
// --------------------
function getProfanityBadgeHTML(containsProfanity, profanityWords) {
  if (containsProfanity) {
    const wordsDisplay = profanityWords && profanityWords.length > 0 
      ? `<div class="profanity-words">Detected words: ${profanityWords.join(', ')}</div>`
      : '';
    return `
      <span class="profanity-badge profanity-yes">Contains Profanity</span>
      ${wordsDisplay}
    `;
  } else {
    return `<span class="profanity-badge profanity-no">No Profanity</span>`;
  }
}

// --------------------
// TEXT INPUT PREDICTION
// --------------------
submitText.addEventListener('click', async () => {
  const text = textInput.value.trim();
  if (!text) return;

  try {
    const res = await fetch('/predict_text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();

    // Display input text, prediction, confidence, and profanity status
    const profanityHTML = getProfanityBadgeHTML(data.contains_profanity, data.profanity_words);
    const censoredTextHTML = data.contains_profanity && data.censored_text
      ? `<div style="margin-top: 10px;"><strong>Censored Version:</strong> ${data.censored_text}</div>`
      : '';

    resultDiv.innerHTML = `
      <div style="margin-bottom: 15px;">
        <strong>Input Text:</strong> ${text}
      </div>
      <div style="margin-bottom: 10px;">
        <strong>Prediction:</strong> ${data.prediction}
        <span style="margin-left: 10px; color: #666;">(Confidence: ${data.confidence}%)</span>
      </div>
      <div style="margin-bottom: 10px;">
        <strong>Profanity Status:</strong> ${profanityHTML}
      </div>
      ${censoredTextHTML}
    `;
  } catch (err) {
    console.error(err);
    resultDiv.innerText = 'Error making prediction';
  }
});

// --------------------
// VOICE INPUT PREDICTION
// --------------------
micButton.addEventListener('click', async () => {
  if (!recording) {
    if (!navigator.mediaDevices) {
      alert('Microphone not supported');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorder = new MediaRecorder(stream);
      audioChunks = [];

      mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
      mediaRecorder.start();
      recording = true;
      micButton.innerText = '🛑';
      micAnimation.style.display = 'block';
    } catch (err) {
      console.error('Microphone access denied:', err);
      alert('Please allow microphone access to use voice input');
    }
  } else {
    mediaRecorder.stop();
    recording = false;
    micButton.innerText = '🎤';
    micAnimation.style.display = 'none';

    mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
      const formData = new FormData();
      formData.append('audio', audioBlob);

      try {
        const res = await fetch('/predict_speech', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();

        // Check if device is mobile
        const isMobile = isMobileDevice();

        // Conditionally show audio playback
        let audioHTML = '';
        if (!isMobile) {
          const audioURL = URL.createObjectURL(audioBlob);
          audioHTML = `
            <div style="margin-top: 15px;">
              <strong>Audio Playback:</strong><br>
              <audio controls style="margin-top: 5px;">
                <source src="${audioURL}" type="audio/webm">
              </audio>
            </div>
          `;
        }

        // Format profanity information
        const profanityHTML = getProfanityBadgeHTML(data.contains_profanity, data.profanity_words);
        const censoredTextHTML = data.contains_profanity && data.censored_text
          ? `<div style="margin-top: 10px;"><strong>Censored Version:</strong> ${data.censored_text}</div>`
          : '';

        // Display recognized text, prediction, confidence, profanity status, and audio player
        resultDiv.innerHTML = `
          <div style="margin-bottom: 15px;">
            <strong>Recognized Text:</strong> ${data.recognized_text || 'Not detected'}
          </div>
          <div style="margin-bottom: 10px;">
            <strong>Prediction:</strong> ${data.prediction}
            <span style="margin-left: 10px; color: #666;">(Confidence: ${data.confidence}%)</span>
          </div>
          <div style="margin-bottom: 10px;">
            <strong>Profanity Status:</strong> ${profanityHTML}
          </div>
          ${censoredTextHTML}
          ${audioHTML}
        `;
      } catch (err) {
        console.error(err);
        resultDiv.innerText = 'Error processing audio';
      }
    };
  }
});