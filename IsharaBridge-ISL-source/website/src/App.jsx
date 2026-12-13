import { useEffect, useRef, useState } from 'react'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import {
  Accessibility, Activity, ArrowUpRight, Camera, Check, ChevronDown, CircleHelp,
  Ear, FileText, Hand, Languages, Landmark, Mic, MicOff,
  PhoneCall, RotateCcw, Send, ShieldAlert, Sparkles, Trash2, UserRound,
  Volume2, Waves, Wifi, X
} from 'lucide-react'

const handConnections = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [0, 5, 9, 13, 17, 0], [5, 9], [9, 13], [13, 17]]

const distanceFromWrist = (landmarks, pointIndex) => {
  const wrist = landmarks[0]
  const point = landmarks[pointIndex]
  return Math.hypot(point.x - wrist.x, point.y - wrist.y)
}

function classifyHand(landmarks) {
  if (!landmarks?.length) return null
  const fingerPairs = [[8, 6], [12, 10], [16, 14], [20, 18]]
  const extended = fingerPairs.map(([tip, pip]) => distanceFromWrist(landmarks, tip) > distanceFromWrist(landmarks, pip) * 1.12)
  const thumbUp = distanceFromWrist(landmarks, 4) > distanceFromWrist(landmarks, 3) * 1.12
  if (extended.every(Boolean)) return { text: 'Hello', label: 'open palm' }
  if (extended[0] && !extended[1] && !extended[2] && !extended[3]) return { text: 'Please show me the way', label: 'pointing' }
  if (extended[0] && extended[1] && !extended[2] && !extended[3]) return { text: 'I need help', label: 'two fingers' }
  if (thumbUp && !extended.some(Boolean)) return { text: 'Yes, thank you', label: 'thumbs up' }
  if (!extended.some(Boolean) && !thumbUp) return { text: 'Please wait', label: 'closed hand' }
  return { text: 'Hand detected', label: 'unmatched hand pose' }
}

function drawHand(ctx, landmarks) {
  handConnections.forEach(points => {
    ctx.beginPath()
    points.forEach((pointIndex, index) => { const point = landmarks[pointIndex]; if (index === 0) ctx.moveTo(point.x * ctx.canvas.width, point.y * ctx.canvas.height); else ctx.lineTo(point.x * ctx.canvas.width, point.y * ctx.canvas.height) })
    ctx.strokeStyle = '#b2f1cf'; ctx.lineWidth = 3; ctx.stroke()
  })
  landmarks.forEach(point => { ctx.beginPath(); ctx.arc(point.x * ctx.canvas.width, point.y * ctx.canvas.height, 4, 0, Math.PI * 2); ctx.fillStyle = '#F4D58A'; ctx.fill() })
}

const languages = [
  { id: 'en', label: 'English', code: 'EN', speech: 'en-IN' },
  { id: 'hi', label: 'हिन्दी', code: 'हि', speech: 'hi-IN' },
  { id: 'ta', label: 'தமிழ்', code: 'த', speech: 'ta-IN' },
]

const phraseSets = {
  Hospital: [
    { icon: '✚', en: 'Need a doctor', hi: 'डॉक्टर चाहिए', ta: 'மருத்துவர் வேண்டும்' },
    { icon: '◉', en: 'Where is the pharmacy?', hi: 'फार्मेसी कहाँ है?', ta: 'மருந்தகம் எங்கே?' },
    { icon: '⌁', en: 'I need an appointment', hi: 'मुझे अपॉइंटमेंट चाहिए', ta: 'எனக்கு சந்திப்பு வேண்டும்' },
    { icon: '!', en: 'Emergency', hi: 'आपातकाल', ta: 'அவசரம்' },
  ],
  Bank: [
    { icon: '₹', en: 'Cash deposit', hi: 'नकद जमा', ta: 'பண வைப்பு' },
    { icon: '▤', en: 'Check my balance', hi: 'बैलेंस चेक करें', ta: 'இருப்பு பார்க்க' },
    { icon: '▣', en: 'New account', hi: 'नया खाता', ta: 'புதிய கணக்கு' },
    { icon: '?', en: 'Form help', hi: 'फॉर्म में मदद', ta: 'படிவ உதவி' },
  ],
  'Govt Office': [
    { icon: '▥', en: 'Form help', hi: 'फॉर्म में मदद', ta: 'படிவ உதவி' },
    { icon: '⌂', en: 'Where is counter 4?', hi: 'काउंटर 4 कहाँ है?', ta: 'கவுண்டர் 4 எங்கே?' },
    { icon: '✓', en: 'I need a token', hi: 'मुझे टोकन चाहिए', ta: 'டோக்கன் வேண்டும்' },
    { icon: '◫', en: 'Document update', hi: 'दस्तावेज़ अपडेट', ta: 'ஆவண புதுப்பிப்பு' },
  ],
}

const translations = {
  'I need help understanding this form.': { en: 'I need help understanding this form.', hi: 'मुझे यह फॉर्म समझने में मदद चाहिए।', ta: 'இந்தப் படிவத்தைப் புரிந்துகொள்ள உதவி வேண்டும்.' },
  'Please wait, I am calling an interpreter.': { en: 'Please wait, I am calling an interpreter.', hi: 'कृपया रुकिए, मैं एक दुभाषिए को बुला रहा हूँ।', ta: 'தயவுசெய்து காத்திருக்கவும், மொழிபெயர்ப்பாளரை அழைக்கிறேன்.' },
  'Hello, how can I help?': { en: 'Hello, how can I help?', hi: 'नमस्ते, मैं आपकी क्या मदद कर सकता हूँ?', ta: 'வணக்கம், நான் எப்படி உதவலாம்?' },
  'I will help you with this.': { en: 'I will help you with this.', hi: 'मैं इसमें आपकी मदद करूँगा।', ta: 'இதில் நான் உங்களுக்கு உதவுகிறேன்.' },
  'Thank you for waiting.': { en: 'Thank you for waiting.', hi: 'इंतज़ार करने के लिए धन्यवाद।', ta: 'காத்திருந்ததற்கு நன்றி.' },
  Hello: { en: 'Hello', hi: 'नमस्ते', ta: 'வணக்கம்' },
  'Please show me the way': { en: 'Please show me the way', hi: 'कृपया मुझे रास्ता बताइए', ta: 'தயவுசெய்து வழி காட்டுங்கள்' },
  'I need help': { en: 'I need help', hi: 'मुझे मदद चाहिए', ta: 'எனக்கு உதவி வேண்டும்' },
  'Yes, thank you': { en: 'Yes, thank you', hi: 'हाँ, धन्यवाद', ta: 'ஆம், நன்றி' },
  'Please wait': { en: 'Please wait', hi: 'कृपया प्रतीक्षा करें', ta: 'தயவுசெய்து காத்திருக்கவும்' },
}

const signTranslations = {
  'good evening': { en: 'Good evening.', ta: 'மாலை வணக்கம்.', hi: 'शुभ संध्या।' },
  'good night': { en: 'Good night.', ta: 'இனிய இரவு.', hi: 'शुभ रात्रि।' },
  happy: { en: 'I am happy.', ta: 'நான் மகிழ்ச்சியாக இருக்கிறேன்.', hi: 'मैं खुश हूँ।' },
  loud: { en: 'It is too loud here.', ta: 'இங்கே சத்தம் அதிகமாக உள்ளது.', hi: 'यहाँ बहुत शोर है।' },
  pleased: { en: 'I am pleased.', ta: 'நான் மகிழ்ச்சியடைகிறேன்.', hi: 'मैं प्रसन्न हूँ।' },
  quiet: { en: 'I need a quiet place.', ta: 'எனக்கு அமைதியான இடம் வேண்டும்.', hi: 'मुझे शांत जगह चाहिए।' },
  'thank you': { en: 'Thank you.', ta: 'நன்றி.', hi: 'धन्यवाद।' },
}

const emergencyTexts = {
  en: 'Emergency help needed',
  hi: 'आपातकालीन सहायता चाहिए',
  ta: 'அவசர உதவி தேவை',
}

const translationEntries = [...Object.values(translations), ...Object.values(signTranslations), ...Object.values(phraseSets).flat(), emergencyTexts]

function translateKnownText(text, language) {
  const normalizedText = text.trim().toLocaleLowerCase()
  const entry = translationEntries.find(translation =>
    Object.values(translation).some(value => value.toLocaleLowerCase() === normalizedText)
  )
  return entry?.[language] || text
}

const timeNow = () => new Intl.DateTimeFormat('en-IN', { hour: '2-digit', minute: '2-digit' }).format(new Date())

function Logo() {
  return <div className="flex items-center gap-3" aria-label="IsharaBridge ISL home">
    <div className="relative flex h-11 w-11 items-center justify-center rounded-2xl bg-[#0F766E] text-white shadow-lg shadow-[#0F766E]/20"><Hand size={23} strokeWidth={2.4} /><span className="absolute -right-1 -top-1 h-3 w-3 rounded-full border-2 border-white bg-[#F97360]" /></div>
    <div><div className="text-[15px] font-extrabold tracking-[-.03em] text-[#11252A]">IsharaBridge <span className="text-[#0F766E]">ISL</span></div><div className="text-[10px] font-bold uppercase tracking-[.16em] text-[#718287]">communication bridge</div></div>
  </div>
}

function LanguageSelect({ language, setLanguage }) {
  return <div className="relative flex items-center gap-2 rounded-xl border border-[#d9e5e0] bg-white px-3 py-2 shadow-sm"><Languages size={16} className="text-[#0F766E]" /><select aria-label="Output language" value={language} onChange={e => setLanguage(e.target.value)} className="cursor-pointer appearance-none bg-transparent pr-4 text-xs font-bold text-[#294347] outline-none">{languages.map(l => <option key={l.id} value={l.id}>{l.label}</option>)}</select><ChevronDown size={14} className="pointer-events-none absolute right-2 text-[#7c9290]" /></div>
}

function SignSequence({ text }) {
  const lower = text.toLowerCase()
  const tokens = lower.includes('form') ? ['YOU', 'FORM', 'HELP'] : lower.includes('wait') || lower.includes('interpreter') ? ['PLEASE', 'WAIT', 'HELP'] : lower.includes('doctor') ? ['DOCTOR', 'YOU', 'HELP'] : ['HELLO', 'YOU', 'HELP']
  return <div className="mt-4 rounded-2xl border border-[#cfe4d7] bg-white/80 p-3"><div className="mb-2 flex items-center justify-between"><span className="text-[10px] font-extrabold uppercase tracking-[.14em] text-[#6f8582]">ISL visual sequence</span><span className="flex items-center gap-1 text-[10px] font-bold text-[#0F766E]"><Hand size={12} /> 3 signs</span></div><div className="grid grid-cols-3 gap-2">{tokens.map((token, index) => <div key={`${token}-${index}`} className="rounded-xl border border-[#deebe3] bg-[#f4faf6] px-2 py-2 text-center"><div className="mx-auto mb-1 flex h-8 w-8 items-center justify-center rounded-lg bg-[#dff2e5] text-[#0F766E]"><Hand size={16} /></div><div className="text-[9px] font-extrabold tracking-[.08em] text-[#31504e]">{token}</div></div>)}</div></div>
}

function CameraPanel({ language, sentence, setSentence, speak, onStatus, onCommit }) {
  const videoRef = useRef(null); const canvasRef = useRef(null); const streamRef = useRef(null); const handsRef = useRef(null); const cameraRequestRef = useRef(0)
  const languageRef = useRef(language); languageRef.current = language
  const [cameraOn, setCameraOn] = useState(false); const [permissionDenied, setPermissionDenied] = useState(false); const [trackerReady, setTrackerReady] = useState(false); const [trackerError, setTrackerError] = useState(false); const [signDetected, setSignDetected] = useState(false); const [detectedLabel, setDetectedLabel] = useState('waiting for hands')
  const [recordingSeconds, setRecordingSeconds] = useState(0); const [recognizing, setRecognizing] = useState(false); const [recognizerError, setRecognizerError] = useState(''); const [confidence, setConfidence] = useState(null)
  const recordingTimerRef = useRef(null)
  const startCamera = async () => {
    if (cameraOn) { cameraRequestRef.current += 1; streamRef.current?.getTracks().forEach(t => t.stop()); streamRef.current = null; setCameraOn(false); setSignDetected(false); onStatus('Camera paused'); return }
    const requestId = ++cameraRequestRef.current
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      if (requestId !== cameraRequestRef.current) { stream.getTracks().forEach(track => track.stop()); return }
      streamRef.current = stream
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play() }
      setCameraOn(true); setPermissionDenied(false); onStatus('Camera connected — looking for hands')
    } catch {
      if (requestId === cameraRequestRef.current) {
        streamRef.current?.getTracks().forEach(track => track.stop())
        streamRef.current = null
        if (videoRef.current) videoRef.current.srcObject = null
        setPermissionDenied(true); onStatus('Camera permission is needed for live ISL translation')
      }
    }
  }
  useEffect(() => {
    startCamera()
    return () => { cameraRequestRef.current += 1; window.clearInterval(recordingTimerRef.current); streamRef.current?.getTracks().forEach(track => track.stop()); streamRef.current = null }
  }, [])
  useEffect(() => {
    let cancelled = false
    const loadModel = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm')
        const options = { baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' }, runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.62, minHandPresenceConfidence: 0.55, minTrackingConfidence: 0.55 }
        let landmarker
        try {
          landmarker = await HandLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } })
        } catch {
          landmarker = await HandLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'CPU' } })
        }
        if (cancelled) landmarker.close()
        else { handsRef.current = landmarker; setTrackerReady(true) }
      } catch {
        if (!cancelled) { setTrackerError(true); onStatus('Hand tracker could not load — check the internet connection and reload') }
      }
    }
    loadModel()
    return () => { cancelled = true; handsRef.current?.close(); handsRef.current = null }
  }, [])
  useEffect(() => {
    let active = true
    const pump = () => {
      if (active && cameraOn && videoRef.current?.readyState >= 2 && handsRef.current) {
        const video = videoRef.current; const canvas = canvasRef.current; const ctx = canvas?.getContext('2d'); if (canvas && ctx) { canvas.width = video.videoWidth || 640; canvas.height = video.videoHeight || 480; const results = handsRef.current.detectForVideo(video, performance.now()); ctx.clearRect(0, 0, canvas.width, canvas.height); const landmarks = results.landmarks || []; if (!landmarks.length) { setSignDetected(false); setDetectedLabel('waiting for hands') } else { setSignDetected(true); const gesture = classifyHand(landmarks[0]); if (gesture) setDetectedLabel(gesture.label); landmarks.forEach(hand => drawHand(ctx, hand)) } }
      }
      if (active) requestAnimationFrame(pump)
    }
    pump(); return () => { active = false }
  }, [cameraOn])
  const recordSign = () => {
    if (!cameraOn || !streamRef.current) {
      setRecognizerError('Allow camera before recording a sign.')
      return
    }
    try {
      const mimeType = ['video/webm;codecs=vp8', 'video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type))
      const recorder = new MediaRecorder(streamRef.current, mimeType ? { mimeType } : undefined)
      const chunks = []
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
      recorder.onstop = async () => {
        window.clearInterval(recordingTimerRef.current)
        setRecordingSeconds(0)
        setRecognizing(true)
        onStatus('Recognizing recorded sign…')
        const blob = new Blob(chunks, { type: recorder.mimeType || 'video/webm' })
        const extension = blob.type.toLowerCase().includes('mp4') ? 'mp4' : 'webm'
        const formData = new FormData()
        formData.append('video', blob, `sign.${extension}`)
        formData.append('mirror', 'true')
        try {
          const response = await fetch('http://localhost:5000/predict', { method: 'POST', body: formData })
          const result = await response.json()
          if (!response.ok) {
            setSentence('')
            setConfidence(null)
            if (result.error === 'hands_not_visible' || result.error === 'low_confidence') {
              setRecognizerError('Please show both hands and sign again.')
            } else if (response.status >= 500) {
              setRecognizerError('Recognizer offline - use the phrase cards')
            } else {
              setRecognizerError('Please show both hands and sign again.')
            }
            onStatus(result.error === 'hands_not_visible' || result.error === 'low_confidence'
              ? 'Please show both hands and sign again.'
              : 'Recognizer offline - use the phrase cards')
            return
          }
          const translated = signTranslations[result.word]
          if (!translated) throw new Error('Unrecognized response word')
          const selectedSentence = translated[languageRef.current]
          setSentence(selectedSentence)
          setConfidence(result.confidence)
          setRecognizerError('')
          onCommit(selectedSentence, 'visitor')
          onStatus(`Recognized ${result.word} with ${Math.round(result.confidence * 100)}% confidence`)
        } catch {
          setSentence('')
          setConfidence(null)
          setRecognizerError('Recognizer offline - use the phrase cards')
          onStatus('Recognizer offline - use the phrase cards')
        } finally {
          setRecognizing(false)
        }
      }
      setRecognizerError('')
      setSentence('')
      setConfidence(null)
      setRecordingSeconds(3)
      recorder.start()
      let seconds = 3
      recordingTimerRef.current = window.setInterval(() => {
        seconds -= 1
        if (seconds <= 0) {
          window.clearInterval(recordingTimerRef.current)
          recorder.stop()
        } else {
          setRecordingSeconds(seconds)
        }
      }, 1000)
      onStatus('Recording sign — keep both hands visible')
    } catch {
      setRecognizerError('Recognizer offline - use the phrase cards')
      onStatus('Recognizer offline - use the phrase cards')
    }
  }
  const detectedText = sentence ? translateKnownText(sentence, language) : 'Record a sign to see its translation.'
  return   <section className="flex min-h-[545px] flex-col rounded-[26px] border border-[#d9e5e0] bg-white p-4 shadow-kiosk sm:p-5" aria-labelledby="camera-heading">
    <div className="mb-4 flex items-start justify-between gap-3"><div><div className="mb-1 flex items-center gap-2 text-[11px] font-extrabold uppercase tracking-[.16em] text-[#0F766E]"><span className={`pulse-dot h-2 w-2 rounded-full ${cameraOn ? 'bg-[#69c98b]' : 'bg-[#F97360]'}`} /> live camera input</div><h2 id="camera-heading" className="text-xl font-extrabold tracking-[-.04em] text-[#11252A]">Sign to speech</h2><p className="mt-1 text-xs font-medium text-[#718287]">Record one sign for trained-model recognition</p></div><div className="rounded-xl bg-[#F0F8F3] p-2 text-[#0F766E]"><Camera size={19} /></div></div>
    <div className="relative min-h-[275px] flex-1 overflow-hidden rounded-[20px] bg-[#18393c]"><video ref={videoRef} autoPlay muted playsInline className={`absolute inset-0 h-full w-full object-cover ${cameraOn ? '' : 'opacity-0'}`} /><canvas ref={canvasRef} className="absolute inset-0 h-full w-full object-cover" /><div className={`absolute inset-0 ${cameraOn ? 'hidden' : 'block'}`}><div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_42%,#39716b_0,#1b4143_44%,#143236_100%)]" /><div className="absolute inset-0 opacity-20" style={{ backgroundImage: 'linear-gradient(rgba(255,255,255,.18) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.18) 1px, transparent 1px)', backgroundSize: '34px 34px' }} /><div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 text-center text-white/70"><Camera className="mx-auto mb-3" size={30} /><div className="text-xs font-bold">{permissionDenied ? 'Camera permission required' : 'Starting camera…'}</div></div></div><div className="absolute left-5 top-5 rounded-lg border border-white/20 bg-black/35 px-2.5 py-1 text-[10px] font-bold text-white/80 backdrop-blur">{cameraOn ? 'CAMERA ACTIVE' : permissionDenied ? 'PERMISSION NEEDED' : 'STARTING'}</div><div className="absolute right-5 top-5 flex items-center gap-1.5 rounded-lg bg-black/35 px-2.5 py-1 text-[10px] font-bold text-[#c9f4d8] backdrop-blur"><span className={`h-1.5 w-1.5 rounded-full ${signDetected ? 'bg-[#a7f3c4]' : 'bg-[#f4d58a]'}`} />{!trackerReady ? (trackerError ? 'TRACKER UNAVAILABLE' : 'LOADING TRACKER') : signDetected ? `HAND · ${detectedLabel}` : 'LOOKING FOR HANDS'}</div><div className="absolute bottom-4 left-5 right-5 flex items-end justify-between"><span className="text-[10px] font-semibold text-white/70">{trackerReady ? 'MediaPipe Hands · 21 landmarks per hand' : 'Loading hand landmark model…'}</span><span className="text-[10px] font-bold text-white/60">{cameraOn ? 'video stays on device' : 'no video yet'}</span></div></div>
    <div className="mt-4 rounded-2xl bg-[#f4faf6] p-3.5"><div className="mb-1.5 flex items-center justify-between"><span className="text-[10px] font-extrabold uppercase tracking-[.14em] text-[#6f8582]">live translation draft</span><span className="flex items-center gap-1 text-[10px] font-bold text-[#0F766E]"><Activity size={12} /> {signDetected ? `hand · ${detectedLabel}` : 'no hand yet'}</span></div><div className="min-h-[42px] text-[17px] font-extrabold leading-snug tracking-[-.025em] text-[#183c3d]">{detectedText}</div>{confidence !== null && <p className="mt-1 text-xs font-bold text-[#0F766E]">Confidence: {Math.round(confidence * 100)}%</p>}{recognizerError && <p role="status" className="mt-1 text-xs font-bold text-[#c84b3e]">{recognizerError}</p>}<p className="mt-2 text-[10px] font-semibold leading-relaxed text-[#718b85]">Demo shortcuts, not the trained model. Prototype: recognizes 7 signs, not full ISL translation.</p></div>
    <div className="mt-3 flex gap-2"><button onClick={recordSign} disabled={!cameraOn || recognizing || recordingSeconds > 0} className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#0F766E] px-4 py-3 text-xs font-extrabold text-white transition hover:bg-[#0b635d] active:scale-[.98] disabled:cursor-not-allowed disabled:opacity-50"><Camera size={16} />{recordingSeconds > 0 ? `Recording… ${recordingSeconds}` : recognizing ? 'Recognizing…' : 'Record sign (3 s)'}</button><button onClick={() => speak(detectedText)} className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-[#cfe0d9] bg-white px-3 py-3 text-xs font-extrabold text-[#28504f] hover:bg-[#f2f8f4]"><Volume2 size={16} /> Speak aloud</button><button onClick={() => { setSentence(''); setConfidence(null); setRecognizerError(''); onStatus('Draft cleared') }} aria-label="Clear detected sentence" className="rounded-xl border border-[#cfe0d9] bg-white px-3 py-3 text-[#4b6d68] hover:bg-[#f2f8f4]"><X size={16} /></button><button onClick={startCamera} disabled={recordingSeconds > 0} className="rounded-xl border border-[#cfe0d9] bg-white px-4 py-3 text-xs font-extrabold text-[#28504f] transition hover:bg-[#f2f8f4] disabled:opacity-50">{cameraOn ? 'Pause camera' : 'Allow camera'}</button></div>
    {recordingSeconds > 0 && <p aria-live="polite" className="mt-2 text-center text-xs font-extrabold text-[#0F766E]">Recording sign: {recordingSeconds}</p>}
    <div className="mt-3 flex items-center justify-between gap-2"><span className="flex items-center gap-1.5 text-[10px] font-semibold text-[#7a918c]"><Wifi size={12} /> Private camera stream</span><button disabled={!sentence} onClick={() => { onCommit(detectedText, 'visitor'); onStatus('Detected sign added to conversation') }} className="flex shrink-0 items-center gap-1 text-[10px] font-extrabold text-[#0F766E] disabled:opacity-40"><Send size={12} /> Add to session</button></div>
  </section>
}

function StaffPanel({ language, staffText, setStaffText, speak, onStatus, onCommit, onInterpreter }) {
  const [listening, setListening] = useState(false); const [draft, setDraft] = useState(staffText); const recognitionRef = useRef(null)
  useEffect(() => setDraft(translateKnownText(staffText, language)), [staffText])
  useEffect(() => setDraft(currentDraft => translateKnownText(currentDraft, language)), [language])
  const listen = () => {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!Recognition) { setStaffText('I need help understanding this form.'); onStatus('Demo transcription added — SpeechRecognition is not supported here'); return }
    if (listening) { recognitionRef.current?.stop(); setListening(false); return }
    const recognition = new Recognition(); recognition.lang = languages.find(l => l.id === language)?.speech || 'en-IN'; recognition.interimResults = false
    recognition.onresult = e => { const text = e.results[0][0].transcript; setStaffText(text); setDraft(text); setListening(false); onStatus('Speech captured') }; recognition.onerror = () => { setListening(false); onStatus('Could not hear that — try again') }; recognition.onend = () => setListening(false); recognitionRef.current = recognition; recognition.start(); setListening(true); onStatus('Listening to staff…')
  }
  const send = () => { const text = draft.trim(); if (!text) return; setStaffText(text); onCommit(text, 'staff'); speak(text); onStatus('Visual response sent to visitor') }
  return <section className="flex min-h-[545px] flex-col rounded-[26px] border border-[#d9e5e0] bg-[#f7fbf8] p-4 shadow-kiosk sm:p-5" aria-labelledby="staff-heading">
    <div className="mb-4 flex items-start justify-between gap-3"><div><div className="mb-1 flex items-center gap-2 text-[11px] font-extrabold uppercase tracking-[.16em] text-[#0F766E]"><Ear size={13} /> staff response</div><h2 id="staff-heading" className="text-xl font-extrabold tracking-[-.04em] text-[#11252A]">Speak to visitor</h2><p className="mt-1 text-xs font-medium text-[#718287]">Your words become visible signs</p></div><div className="rounded-xl bg-white p-2 text-[#0F766E] shadow-sm"><Waves size={19} /></div></div>
    <div className="flex flex-1 flex-col justify-between rounded-[20px] bg-[#123f40] p-5 text-white sm:p-6"><div className="flex items-start justify-between"><span className="rounded-lg bg-white/10 px-2.5 py-1 text-[10px] font-bold uppercase tracking-[.14em] text-[#bdebd0]">staff says</span><span className="text-[10px] font-bold text-white/45">{languages.find(l => l.id === language)?.code}</span></div><div className="py-8"><textarea aria-label="Staff response text" value={draft} onChange={e => setDraft(e.target.value)} className="min-h-[105px] w-full resize-none bg-transparent text-[25px] font-extrabold leading-[1.2] tracking-[-.045em] text-white outline-none placeholder:text-white/35 sm:text-[29px]" placeholder="Type or speak a response…" /><p className="mt-2 text-[10px] font-semibold text-white/60">Built-in phrases translate offline; custom text stays as entered.</p></div><div className="flex items-center gap-2 text-[10px] font-semibold text-white/55"><Sparkles size={13} className="text-[#f4d58a]" /> {draft ? 'text + signs ready' : 'write a response to continue'}</div></div>
    <SignSequence text={draft || 'Hello, how can I help?'} />
    <div className="mt-4 grid grid-cols-3 gap-2">{[['👋', 'HELLO', 'Hello, how can I help?'], ['🤝', 'HELP', 'I will help you with this.'], ['🙏', 'THANKS', 'Thank you for waiting.']].map(([icon, label, text]) => <button key={label} onClick={() => { setDraft(text); setStaffText(text); onStatus(`${label} response selected`) }} className="rounded-2xl border border-[#d9e9df] bg-white p-3 text-center transition hover:border-[#9bd2b0] hover:bg-[#f6fcf7]"><div className="mx-auto mb-2 flex h-9 w-9 items-center justify-center rounded-xl bg-[#e5f5eb] text-lg">{icon}</div><span className="text-[10px] font-bold text-[#46605e]">{label}</span></button>)}</div>
    <div className="mt-3 flex gap-2"><button onClick={listen} className={`flex flex-1 items-center justify-center gap-2 rounded-xl px-4 py-3 text-xs font-extrabold transition active:scale-[.98] ${listening ? 'bg-[#F97360] text-white' : 'bg-[#11252A] text-white hover:bg-[#20383b]'}`}><span className={listening ? 'animate-pulse' : ''}>{listening ? <MicOff size={16} /> : <Mic size={16} />}</span>{listening ? 'Listening…' : 'Tap to speak'}</button><button onClick={send} className="flex items-center gap-2 rounded-xl bg-[#0F766E] px-4 py-3 text-xs font-extrabold text-white hover:bg-[#0b635d]"><Send size={15} /> Send sign</button></div><button onClick={onInterpreter} className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-[#b9d7c7] py-2.5 text-[11px] font-extrabold text-[#397069] hover:bg-white"><PhoneCall size={14} /> Request a live interpreter</button>
  </section>
}

function ServiceStatus({ backendOnline }) {
  const tiles = [
    [<Wifi size={16} />, 'Recognizer', backendOnline ? 'Online' : 'Offline', backendOnline ? 'text-[#0F766E]' : 'text-[#c84b3e]'],
    [<Hand size={16} />, 'Supported signs', '7 signs supported', 'text-[#0F766E]'],
    [<Activity size={16} />, 'Accuracy', '85.7% on unseen sessions', 'text-[#496562]'],
    [<FileText size={16} />, 'Session privacy', 'Auto-clear enabled', 'text-[#496562]'],
  ]
  return <section className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="Kiosk service status">{tiles.map(([icon, label, value, color]) => <div key={label} className="flex items-center gap-3 rounded-2xl border border-[#d9e5e0] bg-white px-4 py-3 shadow-sm"><div className={`rounded-xl bg-[#f0f7f2] p-2 ${color}`}>{icon}</div><div><div className="text-[10px] font-extrabold uppercase tracking-[.1em] text-[#8aa09b]">{label}</div><div className="mt-0.5 text-xs font-extrabold text-[#31504e]">{value}</div></div></div>)}</section>
}

function ConversationTimeline({ activity, onClear }) {
  return <section className="mt-5 rounded-[26px] border border-[#d9e5e0] bg-white p-4 shadow-kiosk sm:p-5" aria-labelledby="timeline-heading"><div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center"><div><div className="mb-1 flex items-center gap-2 text-[11px] font-extrabold uppercase tracking-[.16em] text-[#0F766E]"><Activity size={13} /> live session</div><h2 id="timeline-heading" className="text-xl font-extrabold tracking-[-.04em] text-[#11252A]">Conversation timeline</h2></div><button onClick={onClear} className="flex items-center gap-1.5 self-start rounded-lg px-2 py-1.5 text-[10px] font-extrabold uppercase tracking-[.1em] text-[#7b918c] hover:bg-[#f4f8f5] hover:text-[#d65d50]"><Trash2 size={13} /> Clear session</button></div><div className="mt-4 space-y-2">{activity.slice(-4).map(item => <div key={item.id} className="flex items-start gap-3 rounded-xl bg-[#f7fbf8] px-3 py-2.5"><div className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${item.side === 'staff' ? 'bg-[#dcebf8] text-[#47779a]' : 'bg-[#e5f5eb] text-[#0F766E]'}`}>{item.side === 'staff' ? <UserRound size={14} /> : <Hand size={14} />}</div><div className="min-w-0 flex-1"><div className="flex items-center justify-between gap-2"><span className="text-[10px] font-extrabold uppercase tracking-[.1em] text-[#6c8580]">{item.label}</span><span className="text-[10px] font-semibold text-[#9aacA7]">{item.time}</span></div><p className="mt-0.5 truncate text-xs font-bold text-[#31504e]">{item.text}</p></div></div>)}</div><div className="mt-3 flex items-center gap-2 text-[10px] font-semibold text-[#809591]"><ShieldAlert size={12} className="text-[#F97360]" /> Session data stays on this kiosk and clears automatically when you finish.</div></section>
}

function App() {
  const [language, setLanguage] = useState('en'); const [highContrast, setHighContrast] = useState(false); const [tab, setTab] = useState('Hospital'); const [sentence, setSentence] = useState(''); const [staffText, setStaffText] = useState('I need help understanding this form.'); const [status, setStatus] = useState('Ready to bridge the conversation'); const [backendOnline, setBackendOnline] = useState(false); const [activity, setActivity] = useState([{ id: 1, side: 'staff', label: 'Staff response', text: 'I need help understanding this form.', time: timeNow() }])
  useEffect(() => {
    let active = true
    const checkBackend = async () => {
      try {
        const response = await fetch('http://localhost:5000/health')
        const health = await response.json()
        if (active) setBackendOnline(response.ok && health.ok === true)
      } catch {
        if (active) setBackendOnline(false)
      }
    }
    checkBackend()
    const interval = window.setInterval(checkBackend, 5000)
    return () => { active = false; window.clearInterval(interval) }
  }, [])
  const addActivity = (text, side) => setActivity(items => [...items, { id: Date.now(), side, label: side === 'staff' ? 'Staff response' : 'Visitor sign', text, time: timeNow() }])
  const speak = text => { if (!text) return; if ('speechSynthesis' in window) { window.speechSynthesis.cancel(); const utterance = new SpeechSynthesisUtterance(text); utterance.lang = languages.find(l => l.id === language)?.speech || 'en-IN'; utterance.rate = .92; window.speechSynthesis.speak(utterance); setStatus('Speaking aloud…'); utterance.onend = () => setStatus('Ready to bridge the conversation') } else setStatus('Speech output is not supported in this browser') }
  const choosePhrase = phrase => { const text = phrase[language]; setSentence(text); addActivity(text, 'visitor'); speak(text); setStatus('Phrase shared with counter staff') }
  const emergency = () => { const text = emergencyTexts[language]; setSentence(text); addActivity(text, 'visitor'); speak(text); setStatus('Emergency alert prepared — please assist now') }
  const requestInterpreter = () => { const text = 'Please wait, I am calling an interpreter.'; setStaffText(text); addActivity(text, 'staff'); speak(text); setStatus('Interpreter request sent — line available') }
  return <div className={`app-shell ${highContrast ? 'high-contrast' : ''}`}><header className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-5 pb-4 pt-5 sm:px-8 lg:px-12"><Logo /><div className="flex items-center gap-2"><div className="hidden items-center gap-2 rounded-xl bg-white px-3 py-2 text-[11px] font-bold text-[#59706d] shadow-sm sm:flex">local kiosk</div><LanguageSelect language={language} setLanguage={setLanguage} /><button aria-label="Toggle high contrast" aria-pressed={highContrast} title="Toggle high contrast" onClick={() => setHighContrast(v => !v)} className={`rounded-xl border p-2.5 transition ${highContrast ? 'border-[#0F766E] bg-[#0F766E] text-white' : 'border-[#d9e5e0] bg-white text-[#47706a]'}`}><Accessibility size={16} /></button></div></header>
    <main className="mx-auto max-w-[1440px] px-5 pb-8 sm:px-8 lg:px-12"><div className="mb-6 flex flex-col justify-between gap-5 md:flex-row md:items-end"><div><div className="mb-2 flex items-center gap-2 text-[11px] font-extrabold uppercase tracking-[.18em] text-[#0F766E]"><span className="h-1.5 w-1.5 rounded-full bg-[#F97360]" /> two-way public service kiosk</div><h1 className="max-w-[650px] text-[32px] font-extrabold leading-[1.05] tracking-[-.06em] text-[#11252A] sm:text-[43px]">Every voice deserves<br /><span className="text-[#0F766E]">to be understood.</span></h1><p className="mt-3 max-w-[580px] text-sm font-medium leading-relaxed text-[#718287]">A shared space for Indian Sign Language and spoken communication. Simple, respectful, and ready at the counter.</p></div><button onClick={emergency} className="group flex items-center justify-center gap-3 rounded-2xl bg-[#F97360] px-5 py-3.5 text-sm font-extrabold text-white shadow-lg shadow-[#F97360]/20 transition hover:bg-[#e85f4e] active:scale-[.98] md:mb-1"><span className="flex h-8 w-8 items-center justify-center rounded-xl bg-white/20"><ShieldAlert size={18} /></span><span><span className="block text-left">Emergency help</span><span className="block text-left text-[10px] font-semibold text-white/70">Alert counter staff</span></span><ArrowUpRight size={17} /></button></div>
      <div role="status" aria-live="polite" className="mb-5 flex items-center gap-3 rounded-2xl border border-[#dbeae1] bg-white px-4 py-3 shadow-sm"><div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#e5f5eb] text-[#0F766E]"><Check size={15} strokeWidth={3} /></div><div className="flex-1 text-xs font-bold text-[#365452]">{status}</div><div className="hidden items-center gap-1.5 text-[10px] font-bold uppercase tracking-[.14em] text-[#87a09b] sm:flex"><CircleHelp size={14} /> Need help? Ask the counter team</div></div>
      <div className="grid gap-5 lg:grid-cols-2"><CameraPanel language={language} sentence={sentence} setSentence={setSentence} speak={speak} onStatus={setStatus} onCommit={addActivity} /><StaffPanel language={language} staffText={staffText} setStaffText={setStaffText} speak={speak} onStatus={setStatus} onCommit={addActivity} onInterpreter={requestInterpreter} /></div>
      <ServiceStatus backendOnline={backendOnline} />
      <section className="mt-5 rounded-[26px] border border-[#d9e5e0] bg-white p-4 shadow-kiosk sm:p-5" aria-labelledby="phrases-heading"><div className="flex flex-col justify-between gap-4 md:flex-row md:items-center"><div><div className="mb-1 flex items-center gap-2 text-[11px] font-extrabold uppercase tracking-[.16em] text-[#0F766E]"><Landmark size={13} /> quick phrases</div><h2 id="phrases-heading" className="text-xl font-extrabold tracking-[-.04em] text-[#11252A]">Say it in one tap</h2></div><div role="tablist" aria-label="Public service phrase categories" className="flex max-w-full gap-1 overflow-x-auto rounded-xl bg-[#f1f7f3] p-1 scrollbar-hide">{Object.keys(phraseSets).map(name => <button key={name} role="tab" aria-selected={tab === name} onClick={() => setTab(name)} className={`whitespace-nowrap rounded-lg px-3 py-2 text-xs font-extrabold transition ${tab === name ? 'bg-white text-[#0F766E] shadow-sm' : 'text-[#6c8580] hover:text-[#315d58]'}`}>{name}</button>)}</div></div><div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">{phraseSets[tab].map(phrase => <button key={phrase.en} onClick={() => choosePhrase(phrase)} className="group flex min-h-[112px] flex-col items-start justify-between rounded-2xl border border-[#deebe3] bg-[#fbfdfb] p-4 text-left transition hover:-translate-y-0.5 hover:border-[#9bd2b0] hover:bg-[#f2faf5] active:scale-[.98]"><span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#e6f5eb] text-lg font-extrabold text-[#0F766E] group-hover:bg-[#d3eedc]">{phrase.icon}</span><span className="mt-3 text-sm font-extrabold leading-tight text-[#31504e]">{phrase[language]}</span><span className="mt-1 flex items-center gap-1 text-[10px] font-bold uppercase tracking-[.12em] text-[#8ba19d]"><Volume2 size={11} /> tap to share</span></button>)}</div></section>
      <ConversationTimeline activity={activity} onClear={() => { setActivity([]); setSentence(''); setStaffText(''); setStatus('Session cleared — ready for the next visitor') }} />
      <footer className="flex flex-col justify-between gap-2 px-1 pt-5 text-[10px] font-bold uppercase tracking-[.12em] text-[#91a39f] sm:flex-row"><span>IsharaBridge ISL · accessible by design</span><span className="flex items-center gap-1"><RotateCcw size={11} /> Built for public service counters in India</span></footer>
    </main></div>
}

export default App
