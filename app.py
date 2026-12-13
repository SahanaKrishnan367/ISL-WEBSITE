import os, time, glob
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import streamlit.components.v1 as components
from sign_model import hand_features, hand_vector, make_hands, predict_video

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'isl_model.joblib')
st.set_page_config(page_title='SignSense ISL', page_icon='🤟', layout='wide')

st.markdown("""
<style>
.hero {padding: 1.6rem 1.8rem; border-radius: 16px;
       background: linear-gradient(120deg, #257de0 0%, #6a4fe0 100%); color: white; margin-bottom: 1rem;}
.hero h1 {margin: 0 0 .3rem 0; font-size: 2.1rem; color: white;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .95;}
.card {padding: 1rem 1.2rem; border-radius: 14px; border: 1px solid rgba(128,128,128,.35);
       background: rgba(128,128,128,.08); margin-bottom: .8rem;}
.bigword {font-size: 2.6rem; font-weight: 800; margin: 0; line-height: 1.1;}
.small {font-size: .9rem; opacity: .8;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

def speak_button(word):
    components.html(f"""
    <button onclick="var u=new SpeechSynthesisUtterance('{word}'); u.lang='en-IN'; speechSynthesis.speak(u);"
      style="padding:.55rem 1.1rem;border-radius:10px;border:1px solid #888;background:#257de0;color:white;
             font-size:1rem;cursor:pointer;">🔊 Speak "{word}"</button>""", height=60)


# ---------------------------------------------------------------- sidebar
bundle = load_bundle()
st.sidebar.title('🤟 SignSense ISL')
page = st.sidebar.radio('Go to', ['Home', 'Recognize', 'How it works', 'Results', 'Word guide', 'About'])
st.sidebar.markdown('---')
if bundle:
    st.sidebar.success(f"Model loaded: {len(bundle['words'])} words")
    st.sidebar.caption('Random Forest, hand features only')
else:
    st.sidebar.error('isl_model.joblib not found. Run save_model.py first.')
st.sidebar.caption('Prototype for research. It is not a full ISL translator.')

if 'history' not in st.session_state:
    st.session_state.history = []


# ---------------------------------------------------------------- pages
if page == 'Home':
    st.markdown("""<div class="hero"><h1>SignSense ISL</h1>
    <p>Recognizing Indian Sign Language words from video using both hands and facial expression.</p></div>""",
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><b>The problem</b><br>Deaf and hard-of-hearing people in India often '
                'cannot get an ISL interpreter in hospitals, banks or schools.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><b>The idea</b><br>Track both hands, add facial-expression measures taken '
                'relative to the signer\'s own neutral face, and turn the sign into text.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><b>What is different</b><br>Two hands, a nose-centered face crop, and an '
                'evaluation on recording sessions the model has never seen.</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Words', '7')
    m2.metric('Training videos', '147')
    m3.metric('Unseen-session accuracy', '85.7%', help='Random Forest, hand features')
    m4.metric('Hand extraction', '30–34 fps', help='Laptop CPU, no GPU')
    st.info('Open **Recognize** in the sidebar, upload a short sign video and see the predicted word.')

elif page == 'Recognize':
    st.header('Recognize a sign')
    if not bundle:
        st.error('The model file is missing. Run `python save_model.py` in the project folder first.')
        st.stop()
    st.caption('The model knows only these words: ' + ', '.join(bundle['words']) +
               '. Any other sign will be forced into one of them.')
    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader('Upload a short video of one sign', type=['mp4', 'mov', 'avi', 'mkv', 'webm'])
        mirror = st.checkbox('Mirror the video (tick if it was recorded with a selfie camera)')
        if up:
            st.video(up.getvalue())
        go = st.button('Analyze video', type='primary', disabled=up is None)
    with right:
        if go and up:
            bar = st.progress(0.0, text='Tracking hands…')
            try:
                out = predict_video(up.getvalue(), os.path.splitext(up.name)[1] or '.mp4', mirror, bundle, bar)
            except Exception as e:
                out = {'error': f'Could not process the video: {e}'}
            bar.empty()
            if 'error' in out:
                st.error(out['error'])
            elif out['seen'] < 0.3:
                st.warning('Hands were visible in only %.0f%% of frames. Keep both hands in view and try again.'
                           % (out['seen'] * 100))
            else:
                word, conf = out['words'][0], out['probs'][0]
                st.markdown(f'<div class="card"><span class="small">Predicted word</span>'
                            f'<p class="bigword">{word}</p><span class="small">Confidence {conf:.0%}</span></div>',
                            unsafe_allow_html=True)
                if conf < 0.5:
                    st.warning('Low confidence. This sign may be outside the 7 known words, or the hands were unclear.')
                speak_button(word)
                top = pd.DataFrame({'Probability': out['probs'][:5]}, index=out['words'][:5])
                st.bar_chart(top, horizontal=True)
                k1, k2, k3 = st.columns(3)
                k1.metric('Hands seen', f"{out['seen']:.0%}")
                k2.metric('Extraction speed', f"{out['fps']:.0f} fps")
                k3.metric('Classify time', f"{out['cls_ms']:.0f} ms")
                if out['snapshot'] is not None:
                    st.image(out['snapshot'], caption='Tracked hand points on one frame', width='stretch')
                st.session_state.history.append({'Time': time.strftime('%H:%M:%S'), 'File': up.name,
                                                 'Predicted': word, 'Confidence': f'{conf:.0%}'})
    if st.session_state.history:
        st.subheader('Session history')
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width='stretch', hide_index=True)
        st.download_button('Download history (CSV)', hist.to_csv(index=False), 'session_history.csv', 'text/csv')

elif page == 'How it works':
    st.header('How it works')
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e8f0fe", fontname="Helvetica"];
      Video -> Frames -> Hands -> Features -> Classifier -> Word;
      Frames -> Nose -> "Face crop" -> "Expression measures" -> Features; }""")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="card"><b>1. Track</b><br>MediaPipe finds up to two hands in every frame. A nose-centered '
                'crop makes face detection reliable in full-body videos (28% to 100% of frames).</div>', unsafe_allow_html=True)
    s2.markdown('<div class="card"><b>2. Summarize</b><br>Each video becomes one vector: 402 hand features over three '
                'time segments, and 50 expression features taken relative to the signer\'s neutral face.</div>', unsafe_allow_html=True)
    s3.markdown('<div class="card"><b>3. Classify</b><br>A Random Forest (300 trees) or an SVM predicts the word. '
                'This page uses the hand-only Random Forest.</div>', unsafe_allow_html=True)
    st.markdown('**Why hands only here?** Adding facial expression gave no reliable gain on these 7 words, so the demo uses the simpler model.')

elif page == 'Results':
    st.header('Results')
    st.caption('7 words, 147 videos. "Unseen sessions" means whole recording sessions were held out from training.')
    table = pd.DataFrame({
        'Random split (%)': [96.6, 93.2, 51.7, 57.8, 95.9, 93.9],
        'Unseen sessions (%)': [85.7, 79.6, 17.7, 17.7, 87.1, 76.9]},
        index=['Hand · RF', 'Hand · SVM', 'Expression · RF', 'Expression · SVM', 'Hand+Expr · RF', 'Hand+Expr · SVM'])
    c1, c2 = st.columns([3, 2])
    c1.bar_chart(table)
    c2.dataframe(table, width='stretch')
    st.markdown('Chance level for guessing is about 14%.')
    a, b, c = st.columns(3)
    a.metric('Random split overstated by', '11–14 pts')
    b.metric('Expression gain (RF / SVM)', '+1.4 / −2.7 pts', help='Not a reliable gain')
    c.metric('Expression alone', '17.7%', help='About chance level')
    st.subheader('Per-word balanced accuracy (unseen sessions, hand features)')
    words = pd.DataFrame({'Balanced accuracy': [0.69, 0.62, 0.81, 0.98, 0.69, 0.93, 0.82]},
                         index=['good evening', 'good night', 'happy', 'loud', 'pleased', 'quiet', 'thank you'])
    st.bar_chart(words, horizontal=True)
    st.warning('Facial expression did not give a reliable improvement on these words. They differ mainly by hand '
               'movement; expression matters more for questions and negation, which need fluent signers to record.')

elif page == 'Word guide':
    st.header('Word guide')
    words = bundle['words'] if bundle else ['good evening', 'good night', 'happy', 'loud', 'pleased', 'quiet', 'thank you']
    st.caption('Put a short example clip named like `loud.mp4` or `good_night.mov` in an `examples` folder next to app.py to show it here.')
    cols = st.columns(3)
    for k, w in enumerate(words):
        with cols[k % 3]:
            st.markdown(f'<div class="card"><b>{w}</b></div>', unsafe_allow_html=True)
            found = glob.glob(os.path.join(HERE, 'examples', w.replace(' ', '_') + '.*'))
            if found:
                st.video(found[0])
            else:
                st.caption('No example clip yet.')

else:
    st.header('About')
    st.markdown("""
**SignSense ISL** is a research prototype that recognizes Indian Sign Language words from video using two-hand
tracking and facial-expression measures.

**Technology:** Python 3.11, OpenCV, MediaPipe (Hands, Pose, Face Mesh), NumPy, pandas, scikit-learn, Streamlit.

**Data:** the public INCLUDE dataset (AI4Bharat, CC BY 4.0).

**Limitations**
- Only 7 isolated words from two categories, recorded in one city.
- Not tested by fluent ISL signers; it is not a full translator.
- The demo analyzes a recorded clip; it does not translate continuous signing.
- Facial expression has not been shown to improve accuracy on these words.
""")