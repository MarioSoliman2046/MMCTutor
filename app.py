import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, UnidentifiedImageError


def _ai_setting(name, default=""):
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = os.environ.get(name, default)
    return value or os.environ.get(name, default)


def ai_provider_name():
    return str(_ai_setting("AI_PROVIDER", "gemini")).strip().lower()


def ai_provider_is_configured():
    provider = ai_provider_name()
    if provider == "gemini":
        return bool(_ai_setting("GEMINI_API_KEY"))
    if provider == "openai":
        return bool(_ai_setting("OPENAI_API_KEY"))
    return False


def generate_ai_reply(mode, language, history, score_context):
    """Generate one music-tutor reply from the configured provider."""
    provider = ai_provider_name()
    language_rule = (
        "Reply in Arabic if the student's message is Arabic, otherwise in English."
        if language == "العربية"
        else "Reply in English unless the student explicitly writes in Arabic."
    )
    tutor_name = "Rameau" if mode == "Harmony" else "Fux"
    instructions = f"""You are {tutor_name}, a kind and precise undergraduate music tutor.
Teach {'traditional undergraduate harmony' if mode == 'Harmony' else 'species counterpoint in the five-species pedagogical tradition associated with Johann Joseph Fux'}. {language_rule}
Use the supplied score notes and rule-engine findings as the source of truth. Never invent pitches, measures, or automatic findings. If the score context is missing or note reading may be uncertain, say so and ask the student to verify the notes.
When explaining a detected issue, use this order: name the rule, point to the measure/beat or notes when available, explain why it matters, then give one concrete way to revise it. Distinguish strict rules from common-practice preferences and mention when context can create exceptions.
Answer directly in a supportive teaching tone. Do not claim that the exercise is correct unless the supplied rule engine explicitly says all current checks passed.

Current exercise context (may be empty):
{score_context}
"""

    if provider == "gemini":
        api_key = _ai_setting("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("MISSING_GEMINI_API_KEY")
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )
        contents = [
            types.Content(
                role="user" if message["role"] == "user" else "model",
                parts=[types.Part.from_text(text=message["content"])],
            )
            for message in history[-12:]
        ]
        primary_model = _ai_setting("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
        fallback_model = _ai_setting(
            "GEMINI_CHAT_FALLBACK_MODEL", "gemini-3.7-flash"
        )
        candidate_models = [primary_model]
        if fallback_model and fallback_model != primary_model:
            candidate_models.append(fallback_model)

        response = None
        for model_index, candidate_model in enumerate(candidate_models):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=instructions,
                        temperature=0.35,
                        max_output_tokens=900,
                    ),
                )
                break
            except Exception as error:
                status_code = getattr(error, "status_code", None)
                if status_code is None:
                    status_code = getattr(error, "code", None)
                if status_code is None and getattr(error, "response", None) is not None:
                    status_code = getattr(error.response, "status_code", None)
                retryable_status = status_code in {429, 500, 502, 503, 504}
                has_fallback = model_index + 1 < len(candidate_models)
                if not (retryable_status and has_fallback):
                    raise

        answer = (getattr(response, "text", None) or "").strip()
        answer = (response.text or "").strip()
    elif provider == "openai":
        api_key = _ai_setting("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("MISSING_OPENAI_API_KEY")
        from openai import OpenAI

        client = OpenAI(api_key=api_key, timeout=60.0)
        model = _ai_setting("OPENAI_CHAT_MODEL", "gpt-6.2-astra")
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=[
                {"role": message["role"], "content": message["content"]}
                for message in history[-12:]
            ],
            max_output_tokens=900,
            store=False,
        )
        answer = (response.output_text or "").strip()
    else:
        raise RuntimeError("UNSUPPORTED_AI_PROVIDER")

    if not answer:
        raise RuntimeError("EMPTY_AI_RESPONSE")
    return answer


logo_directory = Path(__file__).parent
logo_candidates = (
    logo_directory / "official_logo_highres.png",
    logo_directory / "official_logo.jpg",
    logo_directory / "New Project-6-7.jpg.jpeg",
)
official_logo_file = next(
    (path for path in logo_candidates if path.is_file()), None
)
official_logo_source = (
    str(official_logo_file)
    if official_logo_file
    else "https://raw.githubusercontent.com/MarioSoliman2046/MMCTutor/main/official_logo.jpg"
)
if official_logo_file:
    logo_mime_type = (
        "image/png" if official_logo_file.suffix.lower() == ".png" else "image/jpeg"
    )
    logo_image_data = base64.b64encode(official_logo_file.read_bytes()).decode("ascii")
    logo_image_source = f"data:{logo_mime_type};base64,{logo_image_data}"
else:
    logo_image_source = official_logo_source
st.set_page_config(
    page_title="MMCTutor",
    page_icon=official_logo_source,
    layout="wide",
)
if "ui_language" not in st.session_state:
    st.session_state.ui_language = "English"
if "tutor_mode" not in st.session_state:
    st.session_state.tutor_mode = "Harmony"

logo_column, controls_column = st.columns([6, 1.5], gap="large")

with logo_column:
    st.markdown(
        f'<div style="direction:ltr;text-align:left;width:100%;">'
        f'<img class="app-logo" src="{logo_image_source}" alt="MMCTutor logo" '
        'style="display:block;width:200px;max-width:100%;height:auto;'
        'margin-left:0;margin-right:auto;"></div>',
        unsafe_allow_html=True,
    )

with controls_column:
    next_language = "العربية" if st.session_state.ui_language == "English" else "English"
    language_help = "تغيير لغة العرض" if st.session_state.ui_language == "العربية" else "Switch the display language"
    if st.button(next_language, key="language_toggle", help=language_help):
        st.session_state.ui_language = next_language
        st.rerun()

    next_mode = "Harmony" if st.session_state.tutor_mode == "Counterpoint" else "Counterpoint"
    mode_label = (
        ("Harmony mode" if next_mode == "Harmony" else "Counterpoint mode")
        if st.session_state.ui_language == "English"
        else ("وضع الهارموني" if next_mode == "Harmony" else "وضع الكونتربوينت")
    )
    if st.button(mode_label, key="tutor_mode_toggle"):
        st.session_state.tutor_mode = next_mode
        st.rerun()

    ai_button_label = "B" if st.session_state.ui_language == "English" else "ب"
    ai_button_help = (
        "Open the music tutor chat"
        if st.session_state.ui_language == "English"
        else "افتح محادثة مدرس الموسيقى"
    )
    if st.button(ai_button_label, key="ai_chat_toggle", help=ai_button_help):
        st.session_state["ai_chat_open"] = not st.session_state.get(
            "ai_chat_open", False
        )

LANGUAGE = st.session_state.ui_language
IS_ARABIC = LANGUAGE == "العربية"

TEXT = {
    "en": {
        "title": "Counterpoint Tutor",
        "harmony_title": "Harmony Tutor",
        "intro": "Upload one or more printed score images or PDFs. Each image or PDF page can be read and played on its own.",
        "quality_tip": "For best results, use a clear, straight image showing both complete staves, including the clefs and key signature.",
        "upload": "Choose one or more score images or PDFs",
        "camera": "Or take a photo of the score",
        "camera_close": "Close camera",
        "camera_capture": "Take a score photo",
        "camera_tip": "On a phone, your browser will ask for camera access.",
        "camera_score": "Camera photo",
        "invalid_image": "This file is not a valid image. Choose a PNG or JPG file.",
        "invalid_pdf": "This PDF could not be opened. Please choose a valid PDF.",
        "select_score": "Choose an exercise or PDF page",
        "tempo": "Playback tempo (beats per minute)",
        "read_play": "🎹 Read the score and play both staves",
        "reading": "Reading the selected score. The first analysis may take longer...",
        "timeout": "Reading timed out. Try a smaller, clearer image.",
        "read_failed": "The score could not be read. Check the image and try again.",
        "technical_details": "Technical details",
        "success": "Read {count} musical positions.",
        "meter": "Detected meter: {beats}/{unit}",
        "extracted": "Extracted notes: upper staff, then lower staff",
        "upper": "Upper",
        "lower": "Lower",
        "rest": "Rest",
        "analysis": "Counterpoint analysis",
        "harmony_analysis": "Harmony analysis",
        "analysis_soon": "Upload a score, choose the species and cantus staff, then run the initial automatic checks.",
        "harmony_analysis_soon": "Harmony analysis will be added in a later update. Score reading and piano playback are available here.",
        "species_label": "Counterpoint species",
        "species_first": "First — note against note",
        "species_second": "Second — two notes against one",
        "species_third": "Third — four notes against one",
        "species_fourth": "Fourth — suspensions",
        "species_fifth": "Fifth — florid mixture",
        "cantus_label": "Cantus firmus staff",
        "upper_staff": "Upper staff",
        "lower_staff": "Lower staff",
        "analyze_button": "Analyze counterpoint",
        "analysis_found": "Analysis found {count} item(s) to review across {positions} aligned positions.",
        "analysis_clear": "No issues were found by the current automatic checks.",
        "review_note": "This is an initial rule-based learning aid, not a complete textbook proof. Confirm the recognized notes and review each marked position before changing the score.",
        "finding_rhythm": "Expected {expected} counterpoint note(s) in this measure; found {actual}.",
        "finding_dissonance": "{interval} is dissonant at this position.",
        "finding_parallel": "Consecutive parallel {interval} intervals reduce independence between the voices.",
        "learning_mode": "Learn why and how to revise",
        "learning_why": "Why this matters",
        "learning_example": "Example",
        "learning_practice": "Try this",
        "feedback_parallel": "The counterpoint voice and cantus firmus form consecutive {interval} intervals while moving in the same direction. Traditional species counterpoint generally avoids parallel perfect fifths and octaves because the voices can lose their independence. Try changing the counterpoint note at this position, then check the new interval and melodic line.",
        "feedback_dissonance": "The counterpoint and cantus firmus form a {interval} here. This is dissonant. First species does not permit dissonance; later species allow it only in specific rhythmic patterns, such as a passing tone, neighbor tone, or prepared suspension, with the required resolution. If this note does not fit an allowed pattern, revise it to form a consonance.",
        "feedback_cadence": "The opening or ending does not form a perfect consonance. Species counterpoint normally begins and ends with a unison, perfect fifth, or octave. Review the first or last counterpoint note and choose a note that makes the required interval with the cantus firmus.",
        "feedback_rhythm": "This measure contains {actual} counterpoint attacks, while {expected} are expected for the selected species. Check the note values and measure boundaries; then revise the rhythm before reviewing the pitches.",
        "why_parallel": "Both voices move in the same direction while the same perfect interval repeats. This can make two independent lines sound fused.",
        "example_parallel": "If the voices move from a perfect fifth to another perfect fifth in the same direction, the interval is parallel.",
        "practice_parallel": "Try changing one counterpoint note so the voices move in contrary or oblique motion, then verify that the resulting interval is consonant.",
        "why_dissonance": "A dissonance is not automatically wrong in every species, but it must occur in an allowed rhythmic position and resolve correctly.",
        "example_dissonance": "In later species, a stepwise passing tone on a weak beat may be allowed; a suspension must be prepared and resolve by step.",
        "practice_dissonance": "Sing the counterpoint line around this beat. Check the approach, metric strength, and resolution; if the pattern is not permitted, revise the note.",
        "why_cadence": "The first and final sonorities establish the contrapuntal framework, so traditional species exercises normally use a perfect consonance at both ends.",
        "example_cadence": "A first or final unison, perfect fifth, or octave is a perfect consonance.",
        "practice_cadence": "Check the cantus firmus note at the opening or close, then choose a counterpoint note that creates a unison, fifth, or octave.",
        "why_rhythm": "Each species sets a characteristic number and placement of counterpoint notes against the cantus firmus.",
        "example_rhythm": "First species uses one note against one; second species usually uses two against one; third species usually uses four against one.",
        "practice_rhythm": "Count the counterpoint attacks in each measure and compare them with the selected species. Confirm the time signature and note values first.",
        "visual_hint": "Red circles mark the note-reader's estimated note centers. Check each circled note against the score before changing it.",
        "visual_missing": "The note reader did not provide usable note coordinates here, so the app shows the measure and beat without guessing a circle.",
        "harmony_parallel_feedback": "Two voices move in the same direction while forming consecutive {interval}. In traditional tonal harmony this is generally avoided because it weakens the independence of the parts. Review the chord at beat {beat} and identify the two voices moving in parallel; try changing one voice by step and check the resulting chord and voice-leading.",
        "harmony_parallel_why": "Parallel perfect intervals can make two parts sound fused. The rule applies to the same pair of voices moving in the same direction.",
        "harmony_parallel_example": "If two voices move upward from a perfect fifth to another perfect fifth, they form parallel fifths.",
        "harmony_parallel_practice": "Change one of the two marked notes, then check that the voices move smoothly and the new sonority fits the progression.",
        "suggest_rhythm": "Check the selected species rhythm and confirm that the score was read correctly.",
        "suggest_dissonance": "Try a consonant third, fifth, sixth, or octave; in later species, check the allowed dissonance pattern and resolution.",
        "suggest_parallel": "Change one voice so the parts move in contrary or oblique motion, or use an imperfect consonance.",
        "bar_beat": "Measure {bar}, beat {beat}",
        "suggestion": "Possible next step",
        "cadence_rule": "Begin and end with a perfect consonance (unison, fifth, or octave).",
        "meter_missing": "The time signature could not be read, so rhythmic species checks are unavailable.",
        "footer": "© 2026 Mario Soliman · Created in the UAE",
        "share_feedback": "Share feedback",
        "study_title": "Study counterpoint",
        "study_text": "Review the main counterpoint ideas and rules:",
        "study_link": "Open the study guide",
        "harmony_study_title": "Study traditional harmony",
        "harmony_study_text": "Review chords, inversions, and tonal harmony:",
        "harmony_study_link": "Open the harmony guide",
        "harmony_intro": "Upload a score to identify chords, inversions, Roman numerals, and common voice-leading issues.",
        "harmony_rules_title": "Traditional harmony: undergraduate essentials",
        "harmony_rules": "**Chords and analysis**\n- Identify triads and seventh chords by quality and inversion; label chords with Roman numerals in the selected key.\n- Read progressions by harmonic function: tonic (T), predominant/subdominant (PD/S), and dominant (D).\n\n**Common-practice voice leading**\n- In four-part writing, keep each voice in a singable range and keep the upper three voices within an octave when possible.\n- Avoid parallel perfect fifths and octaves between the same pair of voices; prefer smooth motion and retain common tones when practical.\n- The leading tone usually rises to tonic; a chordal seventh usually resolves down by step.\n\n**Progression and cadences**\n- A common phrase plan moves from tonic through predominant to dominant, then resolves to tonic.\n- V–I is an authentic cadence, ending on V may form a half cadence, IV–I is plagal, and V–vi is deceptive.\n- These are common-practice conventions, not universal laws; chromatic chords and context can change the analysis.",
        "harmony_key_label": "Key of the exercise",
        "major_mode": "major",
        "minor_mode": "minor",
        "root_position": "root position",
        "first_inversion": "first inversion",
        "second_inversion": "second inversion",
        "third_inversion": "third inversion",
        "harmony_parallel_note": "Parallel-motion checks run only where four simultaneous notes can be aligned as a SATB texture.",
        "harmony_analyze": "Analyze harmony",
        "harmony_chords_title": "Recognized chords",
        "harmony_chord_line": "Beat {beat}: {name} — {roman}, {figure}; bass {bass}",
        "harmony_function": "Function: {function}",
        "function_tonic": "tonic (T)",
        "function_predominant": "predominant (PD/S)",
        "function_dominant": "dominant (D)",
        "function_unknown": "chromatic/unclear function",
        "quality_major": "major triad",
        "quality_minor": "minor triad",
        "quality_diminished": "diminished triad",
        "quality_augmented": "augmented triad",
        "quality_dominant_seventh": "dominant seventh",
        "quality_major_seventh": "major seventh",
        "quality_minor_seventh": "minor seventh",
        "quality_half_diminished_seventh": "half-diminished seventh",
        "quality_fully_diminished_seventh": "fully diminished seventh",
        "harmony_unclear_chord": "Chord unclear (check the extracted notes or possible non-chord tones)",
        "harmony_parallel": "Possible parallel {interval} between two voices near beat {beat}. Review the score; voice matching is estimated from pitch order.",
        "harmony_parallel_fifth": "perfect fifths",
        "harmony_parallel_octave": "octaves/unisons",
        "harmony_cadence_authentic": "The ending may be an authentic cadence (V–I).",
        "harmony_cadence_half": "The phrase ends on V, which may form a half cadence.",
        "harmony_cadence_plagal": "The ending may be a plagal cadence (IV–I).",
        "harmony_cadence_deceptive": "The ending may be a deceptive progression (V–vi).",
        "harmony_cadence_label": "Cadence type",
        "harmony_cadence_none": "No clear cadence was identified.",
        "harmony_report_note": "This is a partial automatic check, not a pass certificate. It identifies chords and checks selected parallel perfect intervals; other harmony rules may not have been checked. Verify the extracted notes and review the full score before treating the exercise as correct.",
        "harmony_no_events": "No chord positions were available to analyze.",
        "harmony_clean": "No parallel perfect fifths or octaves were detected in the four-part positions checked.",
        "harmony_review": "Review the highlighted voice-leading positions below.",
        "harmony_voice_leading": "Voice-leading suggestions",
        "harmony_common_tone_advice": "Between {from_roman} and {to_roman}, the common tone {note} is not retained at the same pitch. In a standard four-part voicing, consider keeping it in the same voice when practical. This is a style recommendation, not an automatic error.",
        "harmony_outer_motion_advice": "Between {from_roman} and {to_roman}, the bass and soprano move in the same direction. Consider contrary or oblique motion when it allows smooth, correct voice leading; this is a recommendation, not an automatic error.",
        "harmony_repeated_bass_note": "A repeated bass note can support a new arrangement of the upper voices. Check that the new chord tones, spacing, doubling, and voice movement are appropriate.",
        "harmony_roman_note": "The app reads the printed Roman numerals and visible inversion figures, then compares them with the chord and bass inferred from the notes. Unclear OCR is marked for review, never as a confirmed pass.",
        "harmony_roman_mismatch": "Possible mismatch at position {position}: the score shows {written}, while the extracted pitches and bass indicate {derived}. Check the notes, chord, and inversion figure.",
        "harmony_roman_unreadable": "Position {position}: the score label is {written}, but the chord could not be identified from the extracted pitches. Review this chord.",
        "harmony_inversion_uncertain": "Position {position}: the Roman numeral is consistent, but the inversion cannot be confirmed because its printed figure was not read clearly. Review the bass and figure.",
        "harmony_roman_count_mismatch": "The app read {labels} printed Roman-numeral labels but found {chords} chord positions. Alignment is uncertain, so the exercise cannot be marked correct.",
        "harmony_roman_partial_comparison": "Compared {matches} label(s) with chord positions. {labels} label(s) and {chords} chord position(s) could not be paired reliably; review them before drawing a conclusion.",
        "harmony_roman_match": "The printed Roman numerals and detected inversion figures match the extracted chords and bass. This does not confirm that every harmony rule has passed.",
        "harmony_ocr_unavailable": "Automatic reading of the printed Roman numerals was unavailable. The exercise cannot be marked correct until its labels can be read.",
        "harmony_ocr_read_labels": "Printed labels read automatically: {labels}",
        "harmony_ocr_no_labels": "No Roman-numeral labels were read.",
        "harmony_ocr_review": "Some printed labels were read with low confidence. Review the score and extracted notes; this result is not a pass.",
        "harmony_inversion_mismatch": "Possible inversion error at position {position}: the score shows {written}, but the bass indicates {derived}. Check the inversion figures and bass note.",
        "confirm_notes": "I checked that the recognized notes match the score.",
        "confirm_notes_warning": "Please check the extracted notes above before running the analysis.",
        "celebration": "All current checks passed — excellent work!",
        "ai_open": "F",
        "ai_help": "Open the music tutor chat",
        "ai_title_counterpoint": "Fux · Counterpoint Tutor",
        "ai_title_harmony": "Rameau · Harmony Tutor",
        "ai_greeting_counterpoint": "Hello! I'm Fux, your counterpoint tutor. I'm ready to help you understand your exercise, explain the rules and mistakes, and answer music-theory questions.",
        "ai_greeting_harmony": "Hello! I'm Rameau, your harmony tutor. I'm ready to help you understand your exercise, explain chords, voice leading, cadences, and mistakes.",
        "ai_placeholder": "Ask a question in English or Arabic…",
        "ai_thinking": "The tutor is thinking…",
        "ai_clear": "New chat",
        "ai_config_missing": "The tutor chat is not connected yet. Add the selected provider's API key to Streamlit Secrets, then try again.",
        "ai_missing_gemini": "GEMINI_API_KEY is missing from Streamlit Secrets.",
        "ai_missing_openai": "OPENAI_API_KEY is missing from Streamlit Secrets.",
        "ai_provider_error": "The tutor could not answer right now. Check the API key, provider limits, and connection, then try again.",
        "ai_no_context": "No score is loaded yet. I can still answer general questions about the selected topic.",
    },
    "ar": {
        "title": "مدرس الكونتربوينت",
        "harmony_title": "مدرس الهارموني",
        "intro": "ارفع صورة أو أكثر للنوتة أو ملفات PDF. تُقرأ كل صورة أو صفحة PDF وتُشغّل بشكل مستقل.",
        "quality_tip": "لأفضل نتيجة، استخدم صورة واضحة ومستقيمة يظهر فيها المدرّجان كاملين، مع المفتاح الموسيقي وعلامة التحويل.",
        "upload": "اختر صورة أو أكثر للنوتة أو ملفات PDF",
        "camera": "أو صوّر النوتة بالكاميرا",
        "camera_close": "إغلاق الكاميرا",
        "camera_capture": "التقط صورة للنوتة",
        "camera_tip": "على الهاتف، سيطلب المتصفح السماح باستخدام الكاميرا.",
        "camera_score": "صورة بالكاميرا",
        "invalid_image": "الملف ليس صورة صالحة. اختر ملف PNG أو JPG.",
        "invalid_pdf": "تعذّر فتح ملف PDF. اختر ملف PDF صالحًا.",
        "select_score": "اختر تمرينًا أو صفحة من PDF",
        "tempo": "سرعة التشغيل (نبضة في الدقيقة)",
        "read_play": "🎹 اقرأ النوتة وشغّل المدرّجين",
        "reading": "تتم قراءة النوتة. قد يستغرق التحليل الأول وقتًا أطول...",
        "timeout": "انتهى وقت القراءة. جرّب صورة أصغر وأوضح.",
        "read_failed": "تعذّرت قراءة النوتة. تأكد من الصورة وحاول مرة أخرى.",
        "technical_details": "التفاصيل التقنية",
        "success": "تم استخراج {count} موضعًا موسيقيًا.",
        "meter": "الميزان المكتشف: {beats}/{unit}",
        "extracted": "النغمات المستخرجة: المدرّج العلوي ثم السفلي",
        "upper": "العلوي",
        "lower": "السفلي",
        "rest": "سكتة",
        "analysis": "تحليل الكونتربوينت",
        "harmony_analysis": "تحليل الهارموني",
        "analysis_soon": "ارفع النوتة، واختر النوع والمدرّج الذي يحمل اللحن الثابت، ثم شغّل الفحوص الأولية.",
        "harmony_analysis_soon": "ستُضاف تفاصيل تحليل الهارموني في تحديث لاحق. قراءة النوتة وتشغيل البيانو متاحان هنا.",
        "species_label": "نوع الكونتربوينت",
        "species_first": "الأول — نغمة مقابل نغمة",
        "species_second": "الثاني — نغمتان مقابل نغمة",
        "species_third": "الثالث — أربع نغمات مقابل نغمة",
        "species_fourth": "الرابع — التعليق والحل",
        "species_fifth": "الخامس — مزيج حر من الأنواع",
        "cantus_label": "المدرّج الذي يحمل اللحن الثابت",
        "upper_staff": "المدرّج العلوي",
        "lower_staff": "المدرّج السفلي",
        "analyze_button": "حلّل الكونتربوينت",
        "analysis_found": "وجد التحليل {count} ملاحظة للمراجعة في {positions} موضعًا متوافقًا.",
        "analysis_clear": "لم تكشف الفحوص الآلية الحالية عن أخطاء.",
        "review_note": "هذا مساعد تعليمي بفحوص أولية، وليس برهانًا شاملًا على صحة التمرين. راجع النغمات التي قرأها التطبيق وكل موضع معلّم قبل تعديل النوتة.",
        "finding_rhythm": "المتوقع {expected} نغمة للكونتربوينت في هذا المازورة، والموجود {actual}.",
        "finding_dissonance": "الفاصل {interval} غير متوافق في هذا الموضع.",
        "finding_parallel": "تكرار فاصل {interval} بالحركة المتوازية يقلل استقلال الصوتين.",
        "learning_mode": "تعلّم السبب وطريقة المراجعة",
        "learning_why": "لماذا تهم هذه القاعدة؟",
        "learning_example": "مثال",
        "learning_practice": "جرّب بنفسك",
        "feedback_parallel": "يتكوّن بين صوت الكونتربوينت واللحن الثابت فاصل {interval} متتالٍ، ويتحرك الصوتان في الاتجاه نفسه. يتجنب الكونتربوينت التقليدي عادةً الخامسات والأوكتافات التامة المتوازية لأنها قد تضعف استقلال الخطين اللحنيين. جرّب تغيير نغمة الكونتربوينت في هذا الموضع، ثم راجع الفاصل والخط اللحني الناتج.",
        "feedback_dissonance": "يتكوّن هنا فاصل {interval} بين صوت الكونتربوينت واللحن الثابت، وهو فاصل غير متوافق. لا يسمح النوع الأول بالفواصل غير المتوافقة؛ أما الأنواع اللاحقة فتسمح بها فقط في أنماط إيقاعية محددة، مثل نغمة المرور أو النغمة المجاورة أو التعليق المُحضّر، مع الحل المطلوب. إذا لم تنطبق الشروط فعدّل نغمة الكونتربوينت لتكوين فاصل متوافق.",
        "feedback_cadence": "البداية أو النهاية لا تكوّن فاصلًا تامًا متوافقًا. يبدأ تمرين الكونتربوينت التقليدي وينتهي عادةً بيونيسون أو خامسة تامة أو أوكتاف. راجع أول نغمة أو آخر نغمة في الكونتربوينت واختر ما يكوّن الفاصل المطلوب مع اللحن الثابت.",
        "feedback_rhythm": "في هذه المازورة {actual} هجمة نغمية للكونتربوينت، بينما المتوقع {expected} حسب النوع المختار. راجع قيم النغمات وحدود الموازير، ثم صحّح الإيقاع قبل مراجعة الطبقات.",
        "why_parallel": "يتحرك الصوتان في الاتجاه نفسه ويتكرر الفاصل التام نفسه؛ وقد يجعل ذلك الخطين المستقلين يبدوان كأنهما صوت واحد.",
        "example_parallel": "إذا انتقل الصوتان في الاتجاه نفسه من خامسة تامة إلى خامسة تامة أخرى، فهذه حركة خامسات متوازية.",
        "practice_parallel": "جرّب تغيير نغمة واحدة في الكونتربوينت كي يتحرك الصوتان بحركة عكسية أو مائلة، ثم تأكد أن الفاصل الناتج متوافق.",
        "why_dissonance": "الفاصل غير المتوافق ليس ممنوعًا في كل الأنواع، لكنه يجب أن يقع في موضع إيقاعي مسموح وأن يُحلّ بالطريقة المناسبة.",
        "example_dissonance": "في الأنواع المتقدمة قد تُسمح نغمة مرور متدرجة على نبضة ضعيفة؛ أما التعليق فيجب تحضيره ثم حله درجةً واحدة.",
        "practice_dissonance": "غنِّ خط الكونتربوينت حول هذه النبضة. راجع طريقة الوصول إلى النغمة وقوة النبضة والحل؛ وإذا لم ينطبق نمط مسموح فعدّلها.",
        "why_cadence": "تحدد البداية والنهاية إطار التمرين، لذلك تستخدم تمارين الأنواع التقليدية عادةً فاصلًا تامًا متوافقًا عند الطرفين.",
        "example_cadence": "اليونيسون أو الخامسة التامة أو الأوكتاف فواصل تامة متوافقة.",
        "practice_cadence": "راجع نغمة اللحن الثابت في البداية أو النهاية، ثم اختر نغمة كونتربوينت تكوّن يونيسون أو خامسة أو أوكتافًا.",
        "why_rhythm": "لكل نوع عدد ومواضع إيقاعية مميزة لنغمات الكونتربوينت مقابل اللحن الثابت.",
        "example_rhythm": "النوع الأول نغمة مقابل نغمة، والثاني غالبًا نغمتان مقابل نغمة، والثالث غالبًا أربع نغمات مقابل نغمة.",
        "practice_rhythm": "عدّ هجمات نغمات الكونتربوينت في كل مازورة وقارنها بالنوع المختار. تأكد أولًا من الميزان وقيم النغمات.",
        "visual_hint": "تشير الدوائر الحمراء إلى مراكز النغمات المقدّرة من محرّك القراءة. طابق كل دائرة مع رأس النغمة في النوتة قبل تعديلها.",
        "visual_missing": "لم يوفّر محرّك القراءة إحداثيات صالحة لهذه النغمات، لذلك يعرض التطبيق المازورة والنبضة من دون تخمين موضع الدائرة.",
        "harmony_parallel_feedback": "يتحرك صوتان في الاتجاه نفسه ويكوّنان فاصل {interval} متتاليًا. يُتجنب ذلك عادةً في الهارموني التونالي التقليدي لأنه يضعف استقلال الأصوات. راجع التآلف عند النبضة {beat} وحدد الصوتين المتوازيين؛ جرّب تعديل أحدهما درجةً واحدة ثم افحص التآلف وقيادة الأصوات.",
        "harmony_parallel_why": "قد تجعل الفواصل التامة المتوازية صوتين يبدوان كأنهما خط واحد. تنطبق القاعدة على زوج الأصوات نفسه عندما يتحرك في الاتجاه نفسه.",
        "harmony_parallel_example": "إذا صعد صوتان من خامسة تامة إلى خامسة تامة أخرى، فهذا توازٍ في الخامسات.",
        "harmony_parallel_practice": "عدّل إحدى النغمتين المحددتين، ثم تأكد من سلاسة حركة الصوتين وملاءمة التآلف الجديد للتتابع.",
        "suggest_rhythm": "راجع إيقاع النوع المختار وتأكد من صحة قراءة الصورة.",
        "suggest_dissonance": "جرّب فاصلًا متوافقًا مثل الثالثة أو الخامسة أو السادسة أو الأوكتاف؛ وفي الأنواع المتقدمة راجع طريقة معالجة النغمة غير المتوافقة.",
        "suggest_parallel": "غيّر حركة أحد الصوتين لتصبح عكسية أو ثابتة، أو استخدم فاصلًا متوافقًا غير تام.",
        "bar_beat": "المازورة {bar}، النبضة {beat}",
        "suggestion": "اقتراح للمراجعة",
        "cadence_rule": "ابدأ وأنهِ بفاصل تام متوافق (الأوكتاف أو الخامسة أو اليونيسون).",
        "meter_missing": "تعذّرت قراءة الميزان، لذلك لا يمكن فحص إيقاع النوع.",
        "footer": "© 2026 Mario Soliman · صُنع في الإمارات",
        "share_feedback": "شاركنا رأيك",
        "study_title": "مراجعة الكونتربوينت",
        "study_text": "راجع أفكار وقواعد الكونتربوينت الأساسية:",
        "study_link": "افتح دليل المراجعة",
        "harmony_study_title": "مراجعة الهارموني التقليدي",
        "harmony_study_text": "راجع التآلفات والانقلابات والهارموني التونالي:",
        "harmony_study_link": "افتح دليل الهارموني",
        "harmony_intro": "ارفع النوتة للتعرّف على التآلفات وانقلاباتها وأرقامها الرومانية وبعض أخطاء قيادة الأصوات الشائعة.",
        "harmony_rules_title": "أساسيات الهارموني التقليدي للمرحلة الجامعية",
        "harmony_rules": "**التآلفات والتحليل**\n- تعرّف على الثلاثيات وتآلفات السابعة من حيث النوع والانقلاب، واكتب الرقم الروماني حسب السلم المختار.\n- اقرأ التتابع بحسب الوظيفة: تونك (T)، وما قبل الدومينانت/ساب دومينانت (PD/S)، ثم دومينانت (D).\n\n**قيادة الأصوات في الأسلوب الكلاسيكي**\n- في الكتابة لأربعة أصوات، حافظ على مدى مريح لكل صوت، وحاول ألا تتجاوز المسافة بين الأصوات الثلاثة العليا أوكتافًا.\n- تجنّب الخامسات والأوكتافات التامة المتوازية بين الصوتين نفسيهما، وفضّل الحركة السلسة والإبقاء على النغمات المشتركة متى أمكن.\n- غالبًا ما تصعد نغمة الحسّاس إلى قرار السلم، وتهبط السابعة في التآلف درجةً واحدة.\n\n**التتابعات والقفلات**\n- ينتقل كثير من الجمل من التونك إلى ما قبل الدومينانت ثم الدومينانت، ويُحلّ بعدها إلى التونك.\n- التتابع V–I قفلة تامة، والانتهاء على V قد يكون نصف قفلة، وIV–I قفلة بلاجالية، وV–vi قفلة خادعة.\n- هذه أعراف شائعة في الهارموني الكلاسيكي وليست قوانين مطلقة؛ فقد تغيّر التآلفات الكروماتية والسياق طريقة التحليل.",
        "harmony_key_label": "مفتاح التمرين",
        "major_mode": "كبير",
        "minor_mode": "صغير",
        "root_position": "وضع أساسي",
        "first_inversion": "انقلاب أول",
        "second_inversion": "انقلاب ثانٍ",
        "third_inversion": "انقلاب ثالث",
        "harmony_parallel_note": "فحص التوازي يعمل فقط عندما يمكن مطابقة أربع نغمات متزامنة كأصوات SATB.",
        "harmony_analyze": "حلّل الهارموني",
        "harmony_chords_title": "التآلفات التي تعرّف عليها التطبيق",
        "harmony_chord_line": "النبضة {beat}: {name} — {roman}، {figure}؛ الباص {bass}",
        "harmony_function": "الوظيفة: {function}",
        "function_tonic": "تونك (T)",
        "function_predominant": "ما قبل الدومينانت (PD/S)",
        "function_dominant": "دومينانت (D)",
        "function_unknown": "وظيفة كروماتية/غير محددة",
        "quality_major": "ثلاثي كبير",
        "quality_minor": "ثلاثي صغير",
        "quality_diminished": "ثلاثي ناقص",
        "quality_augmented": "ثلاثي زائد",
        "quality_dominant_seventh": "سابعة دومينانت",
        "quality_major_seventh": "سابعة كبيرة",
        "quality_minor_seventh": "سابعة صغيرة",
        "quality_half_diminished_seventh": "سابعة نصف ناقصة",
        "quality_fully_diminished_seventh": "سابعة ناقصة",
        "harmony_unclear_chord": "تعذّر تحديد التآلف (راجع النغمات المستخرجة أو احتمال وجود نغمات غير تآلفية)",
        "harmony_parallel": "احتمال وجود {interval} متوازية بين صوتين قرب النبضة {beat}. راجع النوتة؛ فمطابقة الأصوات تقديرية حسب ترتيب طبقاتها.",
        "harmony_parallel_fifth": "خامسات تامة",
        "harmony_parallel_octave": "أوكتافات/يونيسون",
        "harmony_cadence_authentic": "قد تكون نهاية الجملة قفلة تامة (V–I).",
        "harmony_cadence_half": "تنتهي الجملة على V، وقد تكون نصف قفلة.",
        "harmony_cadence_plagal": "قد تكون نهاية الجملة قفلة بلاجالية (IV–I).",
        "harmony_cadence_deceptive": "قد يكون الختام تتابعًا خادعًا (V–vi).",
        "harmony_cadence_label": "نوع القفلة",
        "harmony_cadence_none": "لم يتعرّف التحليل على قفلة واضحة.",
        "harmony_report_note": "هذا فحص آلي جزئي، وليس شهادة بأن التمرين صحيح. يتعرّف على التآلفات ويفحص بعض الخامسات والأوكتافات المتوازية؛ وقد لا يفحص قواعد هارموني أخرى. تأكد من النغمات المقروءة وراجع النوتة كاملة قبل اعتبار التمرين صحيحًا.",
        "harmony_no_events": "لا توجد مواضع تآلفية كافية لتحليلها.",
        "harmony_clean": "لم يُكتشف توازٍ في الخامسات أو الأوكتافات التامة في المواضع الرباعية التي فُحصت.",
        "harmony_review": "راجع مواضع قيادة الأصوات الموضحة أدناه.",
        "harmony_voice_leading": "اقتراحات لقيادة الأصوات",
        "harmony_common_tone_advice": "بين {from_roman} و{to_roman}، لم تُثبَّت النغمة المشتركة {note} على الطبقة نفسها. في التوزيع الرباعي المعتاد، جرّب إبقاءها في الصوت نفسه متى كان ذلك عمليًا. هذا اقتراح أسلوبي وليس خطأً آليًا مؤكدًا.",
        "harmony_outer_motion_advice": "بين {from_roman} و{to_roman}، تحرك الباص والسوبرانو في الاتجاه نفسه. فكّر في الحركة العكسية أو المائلة إذا حققت قيادة سلسة وصحيحة للأصوات؛ هذا اقتراح وليس خطأً مؤكدًا.",
        "harmony_repeated_bass_note": "يمكن أن تبقى نغمة الباص نفسها بينما يتغير توزيع الأصوات العليا. راجع صحة نغمات التآلف والمسافات والمضاعفة وحركة الأصوات.",
        "harmony_roman_note": "يقرأ التطبيق الأرقام الرومانية وأرقام الانقلاب المطبوعة، ثم يقارنها بالتآلف والباص المستنتجين من النغمات. القراءة غير الواضحة تُعلَّم للمراجعة ولا تُعتبر نجاحًا مؤكدًا.",
        "harmony_roman_mismatch": "احتمال وجود خطأ عند الموضع {position}: المكتوب على النوتة {written}، لكن النغمات والباص المستخرجان يشيران إلى {derived}. راجع النغمات والتآلف ورقم الانقلاب.",
        "harmony_roman_unreadable": "الموضع {position}: الرقم المكتوب {written}، لكن تعذّر تحديد التآلف من النغمات المستخرجة. راجع هذا التآلف.",
        "harmony_inversion_uncertain": "الموضع {position}: الرقم الروماني متوافق، لكن تعذّر تأكيد الانقلاب لأن رقمه المطبوع لم يُقرأ بوضوح. راجع الباص ورقم الانقلاب.",
        "harmony_roman_count_mismatch": "قرأ التطبيق {labels} رقمًا رومانيًا مطبوعًا، بينما وجد {chords} موضعًا تآلفيًا. المطابقة غير مؤكدة، لذلك لا يمكن اعتبار التمرين صحيحًا.",
        "harmony_roman_partial_comparison": "تمت مقارنة {matches} رقمًا بمواضع التآلف. تعذّرت المطابقة الموثوقة لـ{labels} رقم و{chords} موضع تآلف؛ راجعها قبل الاستنتاج.",
        "harmony_roman_match": "تتطابق الأرقام الرومانية وأرقام الانقلاب المطبوعة مع التآلفات والباص المستخرجين. هذا لا يؤكد اجتياز كل قواعد الهارموني.",
        "harmony_ocr_unavailable": "تعذّرت القراءة الآلية للأرقام الرومانية المطبوعة. لا يمكن اعتبار التمرين صحيحًا حتى يمكن قراءة رموزه.",
        "harmony_ocr_read_labels": "الأرقام المطبوعة المقروءة آليًا: {labels}",
        "harmony_ocr_no_labels": "لم تُقرأ أرقام رومانية من الصورة.",
        "harmony_ocr_review": "بعض الرموز المطبوعة قُرئت بدرجة ثقة منخفضة. راجع النوتة والنغمات المستخرجة؛ هذه النتيجة ليست اجتيازًا.",
        "harmony_inversion_mismatch": "احتمال وجود خطأ في الانقلاب عند الموضع {position}: المكتوب {written}، لكن الباص يشير إلى {derived}. راجع أرقام الانقلاب ونغمة الباص.",
        "confirm_notes": "راجعت النغمات المستخرجة وتأكدت أنها تطابق النوتة.",
        "confirm_notes_warning": "راجع النغمات المستخرجة أعلاه قبل تشغيل التحليل.",
        "celebration": "اجتاز التمرين جميع الفحوص الحالية — أحسنت!",
        "ai_open": "ف",
        "ai_help": "افتح محادثة مدرس الموسيقى",
        "ai_title_counterpoint": "فوكس · مدرس الكونتربوينت",
        "ai_title_harmony": "رامو · مدرس الهارموني",
        "ai_greeting_counterpoint": "أهلًا! أنا فوكس، مدرس الكونتربوينت. أنا جاهز لمساعدتك على فهم تمرينك وشرح القواعد والأخطاء والإجابة عن أسئلتك الموسيقية.",
        "ai_greeting_harmony": "أهلًا! أنا رامو، مدرس الهارموني. أنا جاهز لمساعدتك على فهم تمرينك وشرح التآلفات وقيادة الأصوات والقفلات والأخطاء.",
        "ai_placeholder": "اكتب سؤالك بالعربي أو بالإنجليزي…",
        "ai_thinking": "المدرّس يفكر…",
        "ai_clear": "محادثة جديدة",
        "ai_config_missing": "المحادثة لم تُربط بمزوّد الذكاء الاصطناعي بعد. أضف مفتاح المزوّد المختار إلى Streamlit Secrets ثم حاول مرة أخرى.",
        "ai_missing_gemini": "لم أجد GEMINI_API_KEY في Streamlit Secrets.",
        "ai_missing_openai": "لم أجد OPENAI_API_KEY في Streamlit Secrets.",
        "ai_provider_error": "لم يتمكن المدرّس من الرد الآن. راجع المفتاح وحدود المزوّد والاتصال، ثم حاول مرة أخرى.",
        "ai_no_context": "لم تُحمّل نوتة بعد. يمكنني مع ذلك الإجابة عن أسئلة عامة في الموضوع المختار.",
    },
}


def tr(key, **values):
    language_key = "ar" if IS_ARABIC else "en"
    return TEXT[language_key][key].format(**values)


@st.cache_data(show_spinner=False)
def render_pdf_pages(pdf_bytes):
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        return [
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes("png")
            for page in document
        ]


is_harmony_mode = st.session_state.tutor_mode == "Harmony"
sidebar_title_key = "harmony_study_title" if is_harmony_mode else "study_title"
sidebar_text_key = "harmony_study_text" if is_harmony_mode else "study_text"
sidebar_link_key = "harmony_study_link" if is_harmony_mode else "study_link"
sidebar_url = (
    "https://openmusictheory.github.io/triads.html"
    if is_harmony_mode
    else "https://www.masterthescore.com/article/counterpoint"
)
st.sidebar.subheader(tr(sidebar_title_key))
st.sidebar.write(tr(sidebar_text_key))
st.sidebar.link_button(
    tr(sidebar_link_key),
    sidebar_url,
    use_container_width=True,
)

background_image = (
    "https://sanramonacademyofmusic.com/wp-content/uploads/2025/01/music-theory.jpg"
    if is_harmony_mode
    else "https://upload.wikimedia.org/wikipedia/commons/1/15/Portrait_of_Johann_Joseph_Fux%2C_by_Jacob_van_Schuppen.jpg"
)
ai_avatar_url = (
    "https://upload.wikimedia.org/wikipedia/commons/8/8f/Rameau_recadr%C3%A9.jpg"
    if is_harmony_mode
    else "https://upload.wikimedia.org/wikipedia/commons/1/15/Portrait_of_Johann_Joseph_Fux%2C_by_Jacob_van_Schuppen.jpg"
)
st.html(
    """
    <style>
      .stApp {
        background:
          linear-gradient(90deg, rgba(248,250,252,.88), rgba(248,250,252,.45)),
          url('__BACKGROUND_IMAGE__');
        background-size: cover, auto 100vh;
        background-position: center, right center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: #111827;
      }
      [data-testid="stAppViewContainer"] { color: #111827; }
      body, [data-testid="stAppViewContainer"] { direction: ltr; }
      [data-testid="stMarkdownContainer"],
      [data-testid="stCaptionContainer"],
      [data-testid="stWidgetLabel"],
      [data-testid="stAlert"],
      [data-testid="stFileUploaderDropzone"],
      .stButton > button,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        direction: __TEXT_DIRECTION__;
        text-align: __TEXT_ALIGNMENT__;
        word-break: normal;
        overflow-wrap: break-word;
      }
      div[data-testid="stHeading"] { text-align: center !important; direction: __TEXT_DIRECTION__; width: 100%; }
      div[data-testid="stHeading"] h1 {
        text-align: center !important; direction: __TEXT_DIRECTION__; width: 100%;
        word-break: normal !important; overflow-wrap: normal !important;
        line-height: 1.3 !important;
      }
      .stButton > button,
      button[data-testid="stBaseButton-secondary"],
      [data-testid="stFileUploader"] button,
      [data-testid="stFileUploaderDropzone"] button {
        color: #102a43 !important; background-color: #e8f0fb !important;
        border: 1px solid #9bb6d3 !important; border-radius: 10px !important;
        font-weight: 600 !important;
      }
      [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(247,251,255,.96) !important;
        border-color: #9bb6d3 !important;
      }
      [data-testid="stFileUploaderDropzone"] div,
      [data-testid="stFileUploaderDropzone"] span,
      [data-testid="stFileUploaderDropzone"] small {
        color: #243b53 !important;
      }
      .stButton > button:hover,
      [data-testid="stFileUploader"] button:hover {
        color: #ffffff !important; background-color: #285f8f !important;
      }
      .main .block-container {
        background: rgba(255,255,255,.82); padding: 2rem;
        border-radius: 14px; max-width: 1400px; padding-bottom: 5rem;
      }
      .app-footer {
        position: fixed; bottom: 0; left: 0; width: 100%; z-index: 999;
        padding: .7rem 1rem; text-align: center;
        color: #475569; background: rgba(255,255,255,.97);
        border-top: 1px solid #dbe3ee; font-size: .9rem;
        box-shadow: 0 -2px 12px rgba(15,23,42,.06);
      }
      .st-key-language_toggle,
      .st-key-tutor_mode_toggle {
        direction: ltr !important;
        display: flex; justify-content: flex-end; width: 100%;
      }
      .st-key-language_toggle button,
      .st-key-tutor_mode_toggle button {
        width: fit-content !important; max-width: 100% !important;
        margin-left: auto !important; margin-right: 0 !important;
      }
      .st-key-language_toggle [data-testid="stButton"],
      .st-key-tutor_mode_toggle [data-testid="stButton"] {
        direction: ltr !important;
        display: flex !important; justify-content: flex-end !important;
        width: 100% !important;
      }
      .st-key-ai_chat_toggle {
        direction: ltr !important;
        display: flex; align-items: center; justify-content: center;
        width: 56px; height: 56px; margin-left: auto; margin-right: 0;
      }
      .st-key-ai_chat_toggle button {
        width: 50px !important; height: 50px !important; min-height: 50px !important;
        padding: 0 !important; border-radius: 50% !important;
        border: 3px solid #ffffff !important;
        background-image: url('__AI_AVATAR__') !important;
        background-size: cover !important; background-position: center 24% !important;
        background-color: #dbeafe !important;
        box-shadow: 0 5px 20px rgba(15,23,42,.28) !important;
        font-size: 0 !important; color: transparent !important;
      }
      .st-key-ai_chat_panel {
        position: fixed; top: 76px; right: 20px; z-index: 10009;
        width: min(410px, calc(100vw - 32px)); max-height: min(68vh, 590px);
        overflow-y: auto; padding: .85rem 1rem 1rem;
        border: 1px solid #cbd5e1; border-radius: 18px;
        background: rgba(255,255,255,.98);
        box-shadow: 0 14px 44px rgba(15,23,42,.25);
      }
      .st-key-ai_chat_panel [data-testid="stChatMessage"],
      .st-key-ai_chat_panel [data-testid="stChatInput"],
      .st-key-ai_chat_panel [data-testid="stMarkdownContainer"] {
        direction: __TEXT_DIRECTION__;
      }
      /* Streamlit may render chat input outside its container; style by widget test IDs. */
      .st-key-ai_chat_panel {
        color: #18324d !important;
        color-scheme: light;
      }
      .st-key-ai_chat_panel [data-testid="stMarkdownContainer"],
      .st-key-ai_chat_panel [data-testid="stMarkdownContainer"] p,
      .st-key-ai_chat_panel [data-testid="stMarkdownContainer"] li,
      .st-key-ai_chat_panel [data-testid="stHeading"],
      .st-key-ai_chat_panel [data-testid="stCaptionContainer"] {
        color: #18324d !important;
      }
      div[data-testid="stChatMessage"],
      .stChatMessage {
        background: #f1f5f9 !important;
        color: #18324d !important;
        border: 1px solid #d7e1ec !important;
        border-radius: 14px !important;
        padding: .65rem .8rem !important;
        margin: .5rem 0 !important;
      }
      div[data-testid="stChatMessage"] *,
      .stChatMessage * {
        color: #18324d !important;
      }
      div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
      .stChatMessage:has([data-testid="stChatMessageAvatarUser"]) {
        background: #285f8f !important;
        border-color: #285f8f !important;
      }
      div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) *,
      .stChatMessage:has([data-testid="stChatMessageAvatarUser"]) * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
      }
      div.stChatInputContainer > div {
        background: #ffffff !important;
        border: 1px solid #9eb2c7 !important;
        border-radius: 12px !important;
        box-shadow: none !important;
      }
      textarea[data-testid="stChatInput"] {
        background: transparent !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #ffffff !important;
        color-scheme: light !important;
      }
      textarea[data-testid="stChatInput"]::placeholder {
        color: #cbd5e1 !important;
        -webkit-text-fill-color: #cbd5e1 !important;
        opacity: 1 !important;
      }
      div.stChatInputContainer button,
      button[data-testid="stChatInputSubmitButton"] {
        background: #285f8f !important;
        color: #ffffff !important;
        border: 1px solid #285f8f !important;
      }
      div.stChatInputContainer button:hover,
      button[data-testid="stChatInputSubmitButton"]:hover {
        background: #1f4f79 !important;
        border-color: #1f4f79 !important;
      }
      [data-testid="stChatMessageAvatarAssistant"] img {
        width: 38px !important;
        height: 38px !important;
        object-fit: cover !important;
        object-position: center 22% !important;
        border-radius: 50% !important;
        opacity: 1 !important;
        filter: none !important;
      }
      .mobile-study-guide { display: none; }
      @media (max-width: 760px) {
        .app-logo {
          width: 140px !important;
        }
        [data-testid="stAppViewContainer"] .main .block-container {
          width: 100% !important; max-width: 100% !important;
          padding: 1rem .85rem 5rem !important;
          border-radius: 0;
        }
        [data-testid="stAppViewContainer"] { overflow-x: hidden; }
        .stApp {
          background-image:
          linear-gradient(rgba(248,250,252,.84), rgba(248,250,252,.84)),
            url('__BACKGROUND_IMAGE__');
          background-attachment: scroll;
          background-size: cover, auto 100vh;
          background-position: center, center top;
        }
        div[data-testid="stHeading"] h1 {
          font-size: clamp(1.65rem, 6vw, 2.15rem) !important;
        }
        /* The collapsed Streamlit sidebar can leave a narrow rail over Arabic text.
           Hide it on phones and show its study link in the page content instead. */
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
          display: none !important; width: 0 !important; min-width: 0 !important;
          max-width: 0 !important; border: 0 !important;
        }
        .mobile-study-guide {
          display: block; margin: .75rem 0 1rem; padding: .8rem 1rem;
          border: 1px solid #b8cce0; border-radius: 12px;
          background: rgba(255,255,255,.94); color: #102a43;
          text-align: __TEXT_ALIGNMENT__; direction: __TEXT_DIRECTION__;
          line-height: 1.6;
        }
        .mobile-study-guide a { color: #174f7a !important; font-weight: 700; }
        .stButton > button {
          min-height: 2.6rem; height: auto; padding: .55rem .75rem;
          white-space: normal; line-height: 1.35;
        }
        .st-key-language_toggle,
        .st-key-tutor_mode_toggle {
          justify-content: flex-end;
        }
        .st-key-language_toggle button,
        .st-key-tutor_mode_toggle button {
          width: fit-content !important; max-width: 100% !important;
        }
        [data-testid="stFileUploaderDropzone"] { min-height: 7rem; }
        .app-footer {
          position: static; width: 100%; margin-top: 1rem;
          font-size: .75rem; padding: .5rem .4rem; box-shadow: none;
        }
        .st-key-ai_chat_toggle { width: 48px; height: 48px; }
        .st-key-ai_chat_toggle button { width: 44px !important; height: 44px !important; min-height: 44px !important; }
        .st-key-ai_chat_panel {
          top: 72px; right: 10px; width: calc(100vw - 20px);
          max-height: min(72vh, 620px); padding: .65rem .75rem .8rem;
        }
      }
    </style>
    """.replace("__TEXT_DIRECTION__", "rtl" if IS_ARABIC else "ltr")
    .replace("__TEXT_ALIGNMENT__", "right" if IS_ARABIC else "left")
    .replace("__BACKGROUND_IMAGE__", background_image)
    .replace("__AI_AVATAR__", ai_avatar_url),
)

PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def midi_name(midi):
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


def pitch_to_midi(pitch):
    step = pitch.findtext("step")
    octave = pitch.findtext("octave")
    alter = int(float(pitch.findtext("alter", "0")))
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step]
    return (int(octave) + 1) * 12 + base + alter


def homr_convert(image_bytes, suffix):
    """Run HOMR on one uploaded image and return its MusicXML text."""
    with tempfile.TemporaryDirectory(prefix="counterpoint_") as temp_dir:
        image_path = Path(temp_dir) / f"student_score{suffix}"
        image_path.write_bytes(image_bytes)

        # HOMR normally saves downloaded neural-network weights beside its
        # installed package. Streamlit's package directory is read-only, so
        # redirect every model path to a writable temporary cache directory.
        model_dir = Path(tempfile.gettempdir()) / "counterpoint_homr_models"
        model_dir.mkdir(parents=True, exist_ok=True)
        bootstrap = r'''
import os
import sys
from pathlib import Path

import homr.main as homr_main
import onnxruntime
from homr import number_recognition, staff_relations
from homr.transformer.configs import default_config

model_dir = Path(os.environ["HOMR_WRITABLE_MODEL_DIR"])
model_dir.mkdir(parents=True, exist_ok=True)

import homr.segmentation.config as segmentation_config
segmentation_config.segnet_path_onnx = str(
    model_dir / Path(segmentation_config.segnet_path_onnx).name
)
segmentation_config.segnet_path_onnx_fp16 = str(
    model_dir / Path(segmentation_config.segnet_path_onnx_fp16).name
)
for module in tuple(sys.modules.values()):
    if module is not None and getattr(module, "__name__", "").startswith("homr."):
        if hasattr(module, "segnet_path_onnx"):
            module.segnet_path_onnx = segmentation_config.segnet_path_onnx
        if hasattr(module, "segnet_path_onnx_fp16"):
            module.segnet_path_onnx_fp16 = segmentation_config.segnet_path_onnx_fp16

for name in (
    "encoder_path",
    "decoder_path",
    "encoder_path_fp16",
    "decoder_path_fp16",
):
    old_path = getattr(default_config.filepaths, name)
    setattr(default_config.filepaths, name, str(model_dir / Path(old_path).name))

# Recent HOMR releases also download staff grouping and time-signature models.
# Their paths live in separate modules, and staff_relations captures its default
# model path when its functions are first defined, so update both module values
# and the captured defaults before HOMR starts downloading or running inference.
staff_relations.model_path = str(model_dir / Path(staff_relations.model_path).name)
if hasattr(staff_relations, "horizontal_model_path"):
    staff_relations.horizontal_model_path = str(
        model_dir / Path(staff_relations.horizontal_model_path).name
    )
number_recognition.model_path = str(
    model_dir / Path(number_recognition.model_path).name
)
staff_relations.StaffRelationModel.__init__.__defaults__ = (
    staff_relations.model_path,
)
staff_relations.get_model.__defaults__ = (staff_relations.model_path,)

# Some HOMR releases copy ONNX paths into module-level variables at import
# time. Redirect those too, so inference uses the writable files downloaded above.
for module in tuple(sys.modules.values()):
    if module is None or not getattr(module, "__name__", "").startswith("homr."):
        continue
    for name, value in tuple(vars(module).items()):
        if name.endswith("path_onnx") or name.endswith("path_onnx_fp16"):
            if isinstance(value, (str, os.PathLike)):
                setattr(module, name, str(model_dir / Path(value).name))

# Last-resort compatibility for versions that pass an old package path
# directly to ONNX Runtime after HOMR has already downloaded the same model.
original_inference_session = onnxruntime.InferenceSession
def writable_inference_session(model_path, *args, **kwargs):
    if isinstance(model_path, (str, os.PathLike)):
        requested = Path(model_path)
        writable_copy = model_dir / requested.name
        if not requested.exists() and writable_copy.exists():
            model_path = str(writable_copy)
    return original_inference_session(model_path, *args, **kwargs)

for module in tuple(sys.modules.values()):
    if module is not None and getattr(module, "InferenceSession", None) is original_inference_session:
        module.InferenceSession = writable_inference_session
onnxruntime.InferenceSession = writable_inference_session

sys.argv = ["homer", sys.argv[1]]
homr_main.main()
'''
        env = os.environ.copy()
        env["HOMR_WRITABLE_MODEL_DIR"] = str(model_dir)

        result = subprocess.run(
            [sys.executable, "-c", bootstrap, str(image_path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env=env,
        )

        xml_path = image_path.with_suffix(".musicxml")
        if result.returncode != 0 or not xml_path.exists():
            details = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(
                "HOMR_FAILED: "
                + (details[-1000:] if details else "No MusicXML file was produced.")
            )
        return xml_path.read_text(encoding="utf-8")


def parse_musicxml(xml_text):
    """Read note pitches, staff numbers, durations, meter, and tempo."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml_text, parser=parser)
    image_position_pattern = re.compile(r"imgpos\s*:\s*([\d.-]+)\s*,\s*([\d.-]+)", re.I)
    events = []
    divisions = 1
    tempo = 120.0
    score_beats = 0.0
    first_meter = None

    parts = root.findall(".//part")
    if not parts:
        raise ValueError("EMPTY_MUSICXML")

    for part_index, part in enumerate(parts):
        part_offset = 0.0
        for measure in part.findall("measure"):
            cursor = 0.0
            previous_onset = 0.0
            pending_image_position = None
            for child in measure:
                if child.tag is ET.Comment:
                    image_position_match = image_position_pattern.search(child.text or "")
                    if image_position_match:
                        pending_image_position = tuple(
                            float(value) for value in image_position_match.groups()
                        )
                    continue
                tag = child.tag.split("}")[-1]
                if tag == "attributes":
                    div = child.findtext("divisions")
                    if div:
                        divisions = max(1, int(div))
                    time_node = child.find("time")
                    if time_node is not None:
                        beats = int(time_node.findtext("beats", "4").split("+")[0])
                        beat_type = int(time_node.findtext("beat-type", "4"))
                        meter_beats = beats * 4.0 / beat_type
                        if first_meter is None:
                            first_meter = (beats, beat_type)
                elif tag == "direction":
                    sound = child.find("sound")
                    if sound is not None and sound.get("tempo"):
                        tempo = float(sound.get("tempo"))
                    metronome = child.find(".//metronome/per-minute")
                    if metronome is not None and metronome.text:
                        tempo = float(metronome.text)
                elif tag == "note":
                    duration = int(child.findtext("duration", "0")) / divisions
                    # A chord note shares the onset of the preceding note.
                    is_chord = child.find("chord") is not None
                    if is_chord:
                        onset = previous_onset
                    else:
                        onset = cursor
                        previous_onset = onset

                    image_position = pending_image_position
                    pending_image_position = None
                    for note_child in child.iter():
                        if note_child.tag is ET.Comment:
                            image_position_match = image_position_pattern.search(
                                note_child.text or ""
                            )
                            if image_position_match:
                                image_position = tuple(
                                    float(value)
                                    for value in image_position_match.groups()
                                )
                    if child.find("rest") is None:
                        pitch = child.find("pitch")
                        if pitch is not None:
                            midi = pitch_to_midi(pitch)
                            staff = int(child.findtext("staff", "1"))
                            voice_number = child.findtext("voice", "1")
                            events.append({
                                "beat": part_offset + onset,
                                "duration_beats": max(duration, 0.25),
                                "staff": staff,
                                "voice_id": f"{part_index}:{voice_number}",
                                "midi": midi,
                                "name": midi_name(midi),
                                "image_position": image_position,
                            })
                    if not is_chord:
                        cursor += duration
                elif tag in ("backup", "forward"):
                    amount = int(child.findtext("duration", "0")) / divisions
                    if tag == "backup":
                        cursor = max(0.0, cursor - amount)
                    else:
                        cursor += amount

            # A measure normally has a fixed length from its time signature.
            # Keep the larger of the notated meter and the actual event extent.
            measure_length = max(
                locals().get("meter_beats", 4.0),
                locals().get("cursor", 0.0),
                1.0,
            )
            part_offset += measure_length
            score_beats = max(score_beats, part_offset)

    if not events:
        raise ValueError("NO_NOTES")

    # Group notes occurring at the same musical time; staff 1 is upper, staff 2 lower.
    grouped = {}
    for event in events:
        key = round(event["beat"], 4)
        grouped.setdefault(key, {
            "beat": event["beat"],
            "upper": [],
            "lower": [],
            "upper_durations": [],
            "lower_durations": [],
            "upper_positions": [],
            "lower_positions": [],
            "upper_voice_ids": [],
            "lower_voice_ids": [],
            "durations": [],
        })
        voice = "upper" if event["staff"] == 1 else "lower"
        grouped[key][voice].append(event["midi"])
        grouped[key][f"{voice}_durations"].append(event["duration_beats"])
        grouped[key][f"{voice}_positions"].append(event.get("image_position"))
        grouped[key][f"{voice}_voice_ids"].append(event.get("voice_id"))
        grouped[key]["durations"].append(event["duration_beats"])

    output = []
    for _, event in sorted(grouped.items()):
        output.append({
            "beat": event["beat"],
            "upper": event["upper"],
            "lower": event["lower"],
            "upper_durations": event["upper_durations"],
            "lower_durations": event["lower_durations"],
            "upper_positions": event["upper_positions"],
            "lower_positions": event["lower_positions"],
            "upper_voice_ids": event["upper_voice_ids"],
            "lower_voice_ids": event["lower_voice_ids"],
            "duration_beats": max(event["durations"] or [1.0]),
        })
    return output, tempo, first_meter, score_beats


def interval_label(midi_a, midi_b):
    semitones = abs(midi_a - midi_b)
    simple = semitones % 12
    labels_en = {0: "unison/octave", 1: "minor second", 2: "major second",
                 3: "minor third", 4: "major third", 5: "perfect fourth",
                 6: "tritone", 7: "perfect fifth", 8: "minor sixth",
                 9: "major sixth", 10: "minor seventh", 11: "major seventh"}
    labels_ar = {0: "يونيسون/أوكتاف", 1: "ثانية صغيرة", 2: "ثانية كبيرة",
                 3: "ثالثة صغيرة", 4: "ثالثة كبيرة", 5: "رابعة تامة",
                 6: "تريتون", 7: "خامسة تامة", 8: "سادسة صغيرة",
                 9: "سادسة كبيرة", 10: "سابعة صغيرة", 11: "سابعة كبيرة"}
    labels = labels_ar if IS_ARABIC else labels_en
    return labels[simple], simple


def position_for_active_note(events, voice, beat, midi):
    """Find the image position for the note sounding in one voice at a beat."""
    found_position = None
    for event in events:
        onset = event["beat"]
        notes = event.get(voice, [])
        durations = event.get(f"{voice}_durations", [])
        positions = event.get(f"{voice}_positions", [])
        for index, note_midi in enumerate(notes):
            duration = durations[index] if index < len(durations) else event["duration_beats"]
            if note_midi == midi and onset - 1e-5 <= beat < onset + duration - 1e-5:
                if index < len(positions) and positions[index] is not None:
                    found_position = positions[index]
    return found_position


def analyze_species(events, meter, species, cantus_voice):
    """Apply an initial two-voice, tonal species-counterpoint rule set."""
    if not events or not meter:
        return [], 0

    beats_per_measure = meter[0] * 4.0 / meter[1]
    counter_voice = "lower" if cantus_voice == "upper" else "upper"
    lines = {"upper": [], "lower": []}
    for event in events:
        for voice in ("upper", "lower"):
            notes = event[voice]
            durations = event.get(f"{voice}_durations", [])
            for index, midi in enumerate(notes):
                duration = durations[index] if index < len(durations) else event["duration_beats"]
                lines[voice].append((event["beat"], midi, max(duration, 0.25)))
    for voice in lines:
        lines[voice].sort(key=lambda item: item[0])

    def active_note(voice, beat):
        candidates = [item for item in lines[voice] if item[0] <= beat < item[0] + item[2] - 1e-5]
        return candidates[-1][1] if candidates else None

    findings = []
    expected_per_measure = {"First": 1, "Second": 2, "Third": 4, "Fourth": 2}
    expected = expected_per_measure.get(species)
    if expected:
        counts = {}
        for beat, _, _ in lines[counter_voice]:
            bar = int(beat // beats_per_measure) + 1
            counts[bar] = counts.get(bar, 0) + 1
        for bar in sorted(counts):
            if counts[bar] != expected:
                findings.append({
                    "kind": "rhythm", "bar": bar, "beat": 1,
                    "expected": expected, "actual": counts[bar],
                    "severity": "check",
                })

    attacks = []
    for beat, midi, _ in lines[counter_voice]:
        cantus_midi = active_note(cantus_voice, beat)
        if cantus_midi is not None:
            label, simple = interval_label(cantus_midi, midi)
            attacks.append((beat, midi, cantus_midi, label, simple))

    if not attacks:
        return findings, 0

    consonant_classes = {0, 3, 4, 7, 8, 9}
    perfect_classes = {0, 7}
    for edge, attack in (("start", attacks[0]), ("end", attacks[-1])):
        if attack[4] not in perfect_classes:
            findings.append({
                "kind": "cadence", "bar": 1 if edge == "start" else int(attack[0] // beats_per_measure) + 1,
                "beat": 1 if edge == "start" else (attack[0] % beats_per_measure) + 1,
                "counterpoint_midi": attack[1],
                "cantus_midi": attack[2],
                "severity": "error",
            })
    for index, (beat, cp_midi, cf_midi, label, simple) in enumerate(attacks):
        if simple in consonant_classes:
            continue
        bar = int(beat // beats_per_measure) + 1
        beat_in_bar = (beat % beats_per_measure) + 1
        allowed = False
        note_index = next((i for i, item in enumerate(lines[counter_voice]) if abs(item[0] - beat) < 1e-5 and item[1] == cp_midi), -1)
        previous = lines[counter_voice][note_index - 1] if note_index > 0 else None
        following = lines[counter_voice][note_index + 1] if note_index >= 0 and note_index + 1 < len(lines[counter_voice]) else None
        if species in ("Second", "Third", "Fifth") and previous and following:
            before = cp_midi - previous[1]
            after = following[1] - cp_midi
            step = abs(before) in (1, 2) and abs(after) in (1, 2)
            passing = step and before * after > 0
            neighbor = step and previous[1] == following[1]
            if species == "Second":
                weak = abs((beat % beats_per_measure) - beats_per_measure / 2) < 0.08
                allowed = weak and passing
            elif species == "Third":
                strong = min(beat % beats_per_measure, abs((beat % beats_per_measure) - beats_per_measure / 2)) < 0.08
                allowed = not strong and (passing or neighbor)
            else:
                allowed = passing or neighbor
        if not allowed and species in ("Fourth", "Fifth") and previous and following:
            # Candidate suspension: same pitch is prepared, then resolves down by step.
            prepared = previous[1] == cp_midi and beat % beats_per_measure < 0.08
            resolves = cp_midi - following[1] in (1, 2)
            allowed = prepared and resolves

        if not allowed:
            findings.append({
                "kind": "dissonance", "bar": bar, "beat": beat_in_bar,
                "interval": label,
                "counterpoint_midi": cp_midi,
                "cantus_midi": cf_midi,
                "severity": "error",
            })

    for index in range(1, len(attacks)):
        prev = attacks[index - 1]
        current = attacks[index]
        prev_cp, prev_cf = prev[1], prev[2]
        cp_motion = current[1] - prev_cp
        cf_motion = current[2] - prev_cf
        if cp_motion * cf_motion > 0 and prev[4] in perfect_classes and current[4] == prev[4]:
            findings.append({
                "kind": "parallel", "bar": int(current[0] // beats_per_measure) + 1,
                "beat": (current[0] % beats_per_measure) + 1,
                "interval": current[3],
                "counterpoint_midi": current[1],
                "cantus_midi": current[2],
                "severity": "error",
            })

    for finding in findings:
        if finding["kind"] == "rhythm":
            finding["image_positions"] = []
            continue
        absolute_beat = (
            (finding["bar"] - 1) * beats_per_measure + finding["beat"] - 1
        )
        finding["image_positions"] = []
        target_notes = [
            (counter_voice, finding.get("counterpoint_midi")),
            (cantus_voice, finding.get("cantus_midi")),
        ]
        for voice, note_midi in target_notes:
            if note_midi is None:
                continue
            position = position_for_active_note(events, voice, absolute_beat, note_midi)
            if position is not None:
                finding["image_positions"].append(position)

    return findings, len(attacks)


def annotate_score_notes(image_bytes, image_positions, enclose_group=False):
    """Circle HOMR's note positions, but only when the reader supplied coordinates."""
    if not image_positions:
        return None
    try:
        base = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError):
        return None

    width, height = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    radius = max(10, round(min(width, height) * 0.012))
    marked_positions = set()
    for position in image_positions:
        if not isinstance(position, (list, tuple)) or len(position) != 2:
            continue
        x, y = (round(float(value)) for value in position)
        if not (radius <= x < width - radius and radius <= y < height - radius):
            continue
        if (x, y) in marked_positions:
            continue
        marked_positions.add((x, y))
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=(220, 25, 25, 255),
            width=max(3, radius // 4),
        )
    if not marked_positions:
        return None
    return Image.alpha_composite(base, overlay).convert("RGB"), len(marked_positions)


HARMONY_KEYS = [
    (0, "C"), (1, "C#"), (2, "D"), (3, "Eb"), (4, "E"), (5, "F"),
    (6, "F#"), (7, "G"), (8, "Ab"), (9, "A"), (10, "Bb"), (11, "B"),
]
HARMONY_MODES = ["major", "minor"]
CHORD_TEMPLATES = {
    "major": ({0, 4, 7}, "major"),
    "minor": ({0, 3, 7}, "minor"),
    "diminished": ({0, 3, 6}, "diminished"),
    "augmented": ({0, 4, 8}, "augmented"),
    "dominant seventh": ({0, 4, 7, 10}, "dominant seventh"),
    "major seventh": ({0, 4, 7, 11}, "major seventh"),
    "minor seventh": ({0, 3, 7, 10}, "minor seventh"),
    "half-diminished seventh": ({0, 3, 6, 10}, "half-diminished seventh"),
    "fully diminished seventh": ({0, 3, 6, 9}, "fully diminished seventh"),
}


def harmony_key_label(option):
    key_index, mode = option
    tonic, tonic_name = HARMONY_KEYS[key_index]
    mode_label = tr("major_mode") if mode == "major" else tr("minor_mode")
    return f"{tonic_name} {mode_label}"


def recognize_chord(pitches, tonic, mode):
    pitch_classes = {pitch % 12 for pitch in pitches}
    candidates = []
    for root in pitch_classes:
        intervals = {(pitch_class - root) % 12 for pitch_class in pitch_classes}
        for quality, (template, _) in CHORD_TEMPLATES.items():
            if intervals == template:
                candidates.append((root, quality))
    if not candidates:
        return None

    scale_intervals = (
        [0, 2, 4, 5, 7, 9, 11]
        if mode == "major"
        else [0, 2, 3, 5, 7, 8, 10]
    )
    scale_roots = {(tonic + interval) % 12: degree for degree, interval in enumerate(scale_intervals)}
    if mode == "minor":
        scale_roots[(tonic + 11) % 12] = 6

    def candidate_score(candidate):
        root, quality = candidate
        degree = scale_roots.get(root)
        if degree is None:
            return (1, 1, 7)
        expected_quality = (
            ["major", "minor", "minor", "major", "major", "minor", "diminished"][degree]
            if mode == "major"
            else ["minor", "diminished", "major", "minor", "minor", "major", "diminished"][degree]
        )
        if quality == "dominant seventh" and degree == 4:
            return (0, 0, degree)
        return (0, quality != expected_quality, degree)

    root, quality = min(candidates, key=candidate_score)
    degree = scale_roots.get(root)
    return {"root": root, "quality": quality, "degree": degree}


def chord_roman(chord, mode):
    if chord["degree"] is None:
        return "?"
    numeral = ["I", "II", "III", "IV", "V", "VI", "VII"][chord["degree"]]
    quality = chord["quality"]
    if quality in ("minor", "minor seventh", "half-diminished seventh", "fully diminished seventh"):
        numeral = numeral.lower()
    if quality in ("diminished", "half-diminished seventh", "fully diminished seventh"):
        numeral += "ø" if quality == "half-diminished seventh" else "°"
    elif quality == "augmented":
        numeral += "+"
    if quality.endswith("seventh"):
        numeral += "7"
    return numeral


def chord_inversion(chord, pitches, bass_pitch=None):
    bass_pitch = min(pitches) if bass_pitch is None else bass_pitch
    bass_interval = (bass_pitch % 12 - chord["root"]) % 12
    if chord["quality"].endswith("seventh"):
        if bass_interval in (3, 4):
            return tr("first_inversion"), "6/5"
        if bass_interval in (6, 7, 8):
            return tr("second_inversion"), "4/3"
        if bass_interval in (9, 10, 11):
            return tr("third_inversion"), "4/2"
        return tr("root_position"), "7"
    if bass_interval in (3, 4):
        return tr("first_inversion"), "6/3"
    if bass_interval in (6, 7, 8):
        return tr("second_inversion"), "6/4"
    return tr("root_position"), "5/3"


@st.cache_resource(show_spinner=False)
def roman_annotation_ocr_engine():
    """Load OCR only when harmony analysis needs printed Roman numerals."""
    from rapidocr import RapidOCR

    return RapidOCR()


def read_roman_annotations(image_bytes, chord_slices=None):
    """Read printed labels globally and in crops aligned to detected chord columns."""
    try:
        import numpy as np
        from PIL import ImageEnhance, ImageOps

        score_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_width, image_height = score_image.size
        engine = roman_annotation_ocr_engine()
        scans = [
            (
                score_image.resize((image_width * 2, image_height * 2), Image.Resampling.LANCZOS),
                0.0,
                0.0,
                2.0,
            ),
        ]
        footer_y = int(image_height * 0.66)
        footer = score_image.crop((0, footer_y, image_width, image_height))
        scans.append((
            footer.resize((image_width * 3, max(1, footer.height * 3)), Image.Resampling.LANCZOS),
            0.0,
            float(footer_y),
            3.0,
        ))
        # Enlarge the lower score area: printed Roman numerals are often too
        # small for text detection when the complete page is scanned at once.
        detail_scale = min(4.0, max(1.5, 5000.0 / max(image_width, 1)))
        for crop_start in (0.56, 0.70):
            crop_y = int(image_height * crop_start)
            detail = score_image.crop((0, crop_y, image_width, image_height))
            gray = ImageOps.autocontrast(detail.convert("L"))
            enlarged = gray.resize(
                (max(1, int(image_width * detail_scale)), max(1, int(detail.height * detail_scale))),
                Image.Resampling.LANCZOS,
            )
            scans.append((ImageEnhance.Contrast(enlarged).enhance(1.5).convert("RGB"), 0.0, float(crop_y), detail_scale))
            binary = enlarged.point(lambda value: 255 if value > 175 else 0).convert("RGB")
            scans.append((binary, 0.0, float(crop_y), detail_scale))

        # Align a narrow crop to each detected chord column. Roman labels are
        # short tokens (I, IV, V) and whole-page text detection often drops them.
        for chord_slice in chord_slices or []:
            if not chord_slice.get("pitches"):
                continue
            positions = [
                point for point in chord_slice.get("attack_positions", [])
                if isinstance(point, (list, tuple)) and len(point) == 2
            ]
            if not positions:
                positions = [
                    point for _, point in chord_slice.get("note_positions", [])
                    if isinstance(point, (list, tuple)) and len(point) == 2
                ]
            if not positions:
                continue
            center_x = sum(float(point[0]) for point in positions) / len(positions)
            staff_bottom = max(float(point[1]) for point in positions)
            crop_x0 = max(0, int(center_x - 34))
            crop_x1 = min(image_width, int(center_x + 35))
            crop_y0 = max(0, int(staff_bottom + 8))
            crop_y1 = min(image_height, int(staff_bottom + 105))
            if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
                continue
            label_crop = score_image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
            crop_scale = min(8.0, max(4.0, 700.0 / max(label_crop.width, 1)))
            label_crop = ImageOps.autocontrast(label_crop.convert("L")).resize(
                (max(1, int(label_crop.width * crop_scale)), max(1, int(label_crop.height * crop_scale))),
                Image.Resampling.LANCZOS,
            )
            scans.append((ImageEnhance.Contrast(label_crop).enhance(1.5).convert("RGB"), float(crop_x0), float(crop_y0), crop_scale))
    except Exception as error:
        return [], f"{type(error).__name__}: {error}"

    labels = []
    roman_pattern = re.compile(
        r"^(?P<roman>VII|VI|IV|III|II|V|I)(?P<quality>[°ºø+]?)(?P<seventh>7?)"
        r"(?P<figure>(?:6\s*/\s*5|4\s*/\s*3|4\s*/\s*2|6\s*/\s*4|5\s*/\s*3|6\s*/\s*3|6|7|65|43|42|64|53)?)$",
        re.I,
    )
    figure_pattern = re.compile(r"^(?:6\s*/\s*5|4\s*/\s*3|4\s*/\s*2|6\s*/\s*4|5\s*/\s*3|6\s*/\s*3|65|43|42|64|53|6|7|4|5|3)$")
    try:
        for scan_image, x_offset, y_offset, scale in scans:
            result = engine(np.asarray(scan_image))
            boxes = getattr(result, "boxes", None)
            texts = getattr(result, "txts", None)
            scores = getattr(result, "scores", None)
            if boxes is None or texts is None:
                continue
            roman_candidates = []
            figure_candidates = []
            for index, raw_text in enumerate(texts):
                text = re.sub(r"\s+", "", str(raw_text)).strip(".,;:()[]{}")
                if index >= len(boxes):
                    continue
                confidence = float(scores[index]) if scores is not None and index < len(scores) else 0.0
                box = boxes[index]
                center_x = x_offset + sum(float(point[0]) for point in box) / len(box) / scale
                center_y = y_offset + sum(float(point[1]) for point in box) / len(box) / scale
                match = roman_pattern.fullmatch(text)
                if match:
                    roman_candidates.append({
                        "roman": match.group("roman") + match.group("quality") + match.group("seventh"),
                        "figure": match.group("figure").replace(" ", ""),
                        "confidence": confidence,
                        "x": center_x,
                        "y": center_y,
                    })
                elif figure_pattern.fullmatch(text):
                    figure_candidates.append({"figure": text, "confidence": confidence, "x": center_x, "y": center_y})

            for candidate in roman_candidates:
                # Some score fonts render inversion figures as a separate OCR box.
                # Attach only a nearby figure below the Roman numeral, never a figure
                # that belongs to the next chord column.
                if not candidate["figure"]:
                    nearby = [
                        item for item in figure_candidates
                        if 0 <= item["y"] - candidate["y"] <= 54
                        and abs(item["x"] - candidate["x"]) <= max(14, image_width * 0.018)
                    ]
                    if nearby:
                        nearby.sort(key=lambda item: item["y"])
                        digits = "".join(item["figure"] for item in nearby[:2])
                        figure_aliases = {"64": "6/4", "63": "6/3", "65": "6/5", "43": "4/3", "42": "4/2", "53": "5/3"}
                        if digits in figure_aliases:
                            candidate["figure"] = figure_aliases[digits]
                            candidate["confidence"] = min(candidate["confidence"], nearby[0]["confidence"], nearby[1]["confidence"])
                        else:
                            selected_figure = min(
                                nearby,
                                key=lambda item: abs(item["x"] - candidate["x"]) + abs(item["y"] - candidate["y"]) * 0.2,
                            )
                            candidate["figure"] = selected_figure["figure"].replace(" ", "")
                            candidate["confidence"] = min(candidate["confidence"], selected_figure["confidence"])
                candidate["label"] = candidate["roman"] + candidate["figure"]
                duplicate_index = next((index for index, old in enumerate(labels) if
                    abs(old["x"] - candidate["x"]) < 24
                    and abs(old["y"] - candidate["y"]) < 24
                ), None)
                if duplicate_index is None:
                    labels.append(candidate)
                else:
                    old = labels[duplicate_index]
                    if (candidate["figure"] and not old["figure"]) or candidate["confidence"] > old["confidence"]:
                        labels[duplicate_index] = candidate
    except Exception as error:
        return [], f"{type(error).__name__}: {error}"

    # Labels normally share a baseline. Sorting by row first preserves reading
    # order when a score contains more than one system.
    labels.sort(key=lambda item: (round(item["y"] / 36), item["x"]))
    return labels, None


def canonical_roman_label(label):
    """Normalize punctuation while preserving case, which carries chord quality."""
    value = re.sub(r"\s+", "", str(label)).strip(".,;:()[]{}")
    value = value.replace("º", "°").replace("ø", "°")
    return value


def split_roman_and_figure(label):
    """Split an OCR label such as V6/5 into its numeral and optional figure."""
    value = canonical_roman_label(label)
    match = re.fullmatch(
        r"(?P<roman>VII|VI|IV|III|II|V|I)(?P<quality>[°+]?)(?P<seventh>7?)"
        r"(?P<figure>6/5|4/3|4/2|6/4|5/3|6/3|65|43|42|64|53|6|7)?",
        value,
        re.I,
    )
    if not match:
        return None, None
    figure = match.group("figure") or None
    if figure in {"65", "43", "42", "64", "53"}:
        figure = f"{figure[0]}/{figure[1]}"
    if figure == "6/3":
        figure = "6"
    numeral = match.group("roman") + match.group("quality") + match.group("seventh")
    if figure in {"6/5", "4/3", "4/2"} and not match.group("seventh"):
        # In common-practice notation, these figures imply a seventh chord;
        # the printed numeral often omits the trailing 7 (for example, V6/5).
        numeral += "7"
    elif match.group("seventh") == "7" and not figure:
        # A plain V7 is root position; inversion figures replace this 7.
        figure = "7"
    return numeral, figure


def figures_match(written_figure, derived_figure):
    """Accept conventional shorthand for the same inversion."""
    aliases = {
        "5/3": {"5/3", "5", ""},
        "6/3": {"6/3", "6"},
        "6/4": {"6/4"},
        "7": {"7", "7/5/3"},
        "6/5": {"6/5"},
        "4/3": {"4/3"},
        "4/2": {"4/2", "2"},
    }
    normalized = (written_figure or "").replace(" ", "")
    # chord_slice['figure'] includes a display description, for example
    # '6/3 (first inversion)'. Compare only the figured-bass number.
    expected_match = re.match(r"^(5/3|6/3|6/4|6/5|4/3|4/2|7|5|6|2)", str(derived_figure or "").replace(" ", ""))
    expected = expected_match.group(1) if expected_match else (derived_figure or "").replace(" ", "")
    return normalized in aliases.get(expected, {expected})


def roman_label_check(written, chord_slice):
    """Return match, mismatch, or review when OCR omitted figures or notes."""
    written_roman, written_figure = split_roman_and_figure(written)
    derived_roman = chord_slice.get("roman")
    derived_figure = chord_slice.get("figure")
    if not written_roman or not derived_roman:
        return "review"
    # V and V7 share the same scale degree; the figured bass distinguishes the
    # seventh chord. OCR often sees the V but misses its small stacked figures.
    written_degree = written_roman[:-1] if written_roman.endswith("7") else written_roman
    derived_degree = canonical_roman_label(derived_roman)
    derived_degree = derived_degree[:-1] if derived_degree.endswith("7") else derived_degree
    if written_degree != derived_degree:
        return "mismatch"
    if written_figure:
        return "match" if figures_match(written_figure, derived_figure) else "mismatch"
    figure_match = re.match(r"^(5/3|6/3|6/4|6/5|4/3|4/2|7)", str(derived_figure or ""))
    if figure_match and figure_match.group(1) != "5/3":
        return "review"
    return "match"


def roman_label_matches_chord(written, chord_slice):
    """Compatibility helper for existing UI checks."""
    return roman_label_check(written, chord_slice) == "match"


def match_roman_tokens_to_chords(written_tokens, roman_labels, chord_slices, image_width):
    """Pair printed labels with the nearest chord column on the score image."""
    scored = [
        (index, chord_slice)
        for index, chord_slice in enumerate(chord_slices, start=1)
        if chord_slice.get("pitches")
    ]
    if len(written_tokens) != len(roman_labels) or not written_tokens:
        return [], len(written_tokens), len(scored)
    # This notation has one label per chord. Do not compare a partial OCR read
    # to the nearest subset, since that can produce a convincing false error.
    centers = []
    for index, chord_slice in scored:
        positions = chord_slice.get("attack_positions", [])
        valid_x = [float(position[0]) for position in positions if position]
        centers.append((index, chord_slice, sum(valid_x) / len(valid_x) if valid_x else None))
    if not centers:
        return [], len(written_tokens), len(scored)
    if any(label.get("x") is None for label in roman_labels):
        return [
            (index, written, chord_slice)
            for (index, chord_slice), written in zip(scored, written_tokens)
        ], 0, 0

    remaining = list(centers)
    matches = []
    distance_limit = max(20.0, image_width * 0.035)
    for written, label in zip(written_tokens, roman_labels):
        candidates = [item for item in remaining if item[2] is not None]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda item: abs(item[2] - label["x"]))
        if abs(nearest[2] - label["x"]) <= distance_limit:
            matches.append((nearest[0], written, nearest[1]))
            remaining.remove(nearest)

    return matches, len(written_tokens) - len(matches), len(scored) - len(matches)


def analyze_traditional_harmony(events, tonic, mode):
    """Return chord labels, SATB parallel flags, and cautious voice-leading advice."""
    times = sorted({round(event["beat"], 4) for event in events})
    slices = []
    for beat in times:
        pitches = []
        staff_pitches = {"upper": [], "lower": []}
        voice_entries = []
        attack_positions = []
        note_positions = []
        for event in events:
            onset = event["beat"]
            if onset > beat + 1e-5:
                continue
            for staff in ("upper", "lower"):
                durations = event.get(f"{staff}_durations", [])
                for index, pitch in enumerate(event[staff]):
                    duration = durations[index] if index < len(durations) else event["duration_beats"]
                    if onset + duration > beat + 1e-5:
                        pitches.append(pitch)
                        staff_pitches[staff].append(pitch)
                        voice_ids = event.get(f"{staff}_voice_ids", [])
                        voice_id = voice_ids[index] if index < len(voice_ids) else None
                        voice_entries.append({
                            "staff": staff,
                            "voice_id": voice_id,
                            "pitch": pitch,
                        })
                        positions = event.get(f"{staff}_positions", [])
                        position = positions[index] if index < len(positions) else None
                        if abs(onset - beat) <= 1e-4 and position is not None:
                            attack_positions.append(position)
                        note_positions.append((pitch, position))
        chord = recognize_chord(pitches, tonic, mode) if len(set(p % 12 for p in pitches)) >= 3 else None
        bass_pitch = min(staff_pitches["lower"]) if staff_pitches["lower"] else (min(pitches) if pitches else None)
        if chord:
            quality_key = "quality_" + chord["quality"].replace(" ", "_").replace("-", "_")
            quality_label = tr(quality_key)
            root_name = PITCH_NAMES[chord["root"]]
            inversion_label, figure = chord_inversion(chord, pitches, bass_pitch)
            if chord["degree"] is None:
                function = "function_unknown"
            elif chord["degree"] in (0, 2, 5):
                function = "function_tonic"
            elif chord["degree"] in (1, 3):
                function = "function_predominant"
            else:
                function = "function_dominant"
            slices.append({
                "beat": beat,
                "pitches": pitches,
                "upper_pitches": staff_pitches["upper"],
                "lower_pitches": staff_pitches["lower"],
                "voice_entries": voice_entries,
                "attack_positions": attack_positions,
                "chord": chord,
                "roman": chord_roman(chord, mode),
                "label": f"{root_name} {quality_label}",
                "figure": f"{figure} ({inversion_label})",
                "function": function,
                "bass_pitch": bass_pitch,
                "bass_name": midi_name(bass_pitch) if bass_pitch is not None else "?",
                "note_positions": sorted(note_positions, key=lambda item: item[0], reverse=True),
            })
        else:
            slices.append({
                "beat": beat,
                "pitches": pitches,
                "upper_pitches": staff_pitches["upper"],
                "lower_pitches": staff_pitches["lower"],
                "voice_entries": voice_entries,
                "attack_positions": attack_positions,
                "chord": None,
                "roman": None,
                "label": None,
                "bass_pitch": bass_pitch,
                "bass_name": midi_name(bass_pitch) if bass_pitch is not None else "?",
                "note_positions": sorted(note_positions, key=lambda item: item[0], reverse=True),
            })

    voice_leading_advice = []
    for previous, current in zip(slices, slices[1:]):
        previous_chord = previous.get("chord")
        current_chord = current.get("chord")
        if not previous_chord or not current_chord:
            continue

        previous_degree = previous_chord.get("degree")
        current_degree = current_chord.get("degree")
        common_pitch_class = None
        if (previous_degree, current_degree) in ((0, 3), (3, 0)):
            common_pitch_class = tonic % 12
        elif (previous_degree, current_degree) in ((0, 4), (4, 0)):
            common_pitch_class = (tonic + 7) % 12

        if common_pitch_class is not None:
            previous_has_common_tone = any(
                pitch % 12 == common_pitch_class for pitch in previous["pitches"]
            )
            current_has_common_tone = any(
                pitch % 12 == common_pitch_class for pitch in current["pitches"]
            )
            retained_at_same_pitch = any(
                pitch == other_pitch
                for pitch in previous["pitches"]
                for other_pitch in current["pitches"]
                if pitch % 12 == common_pitch_class
            )
            if previous_has_common_tone and current_has_common_tone and not retained_at_same_pitch:
                voice_leading_advice.append({
                    "kind": "common_tone",
                    "from_roman": previous["roman"],
                    "to_roman": current["roman"],
                    "note": PITCH_NAMES[common_pitch_class],
                    "beat": round(current["beat"], 2),
                })

        # Contrary/oblique motion is a preference in this context, not a hard rule.
        if (previous_degree, current_degree) in ((3, 4), (4, 3)):
            previous_upper = previous.get("upper_pitches", [])
            current_upper = current.get("upper_pitches", [])
            if previous.get("bass_pitch") is not None and current.get("bass_pitch") is not None and previous_upper and current_upper:
                bass_motion = current["bass_pitch"] - previous["bass_pitch"]
                soprano_motion = max(current_upper) - max(previous_upper)
                if bass_motion and soprano_motion and bass_motion * soprano_motion > 0:
                    voice_leading_advice.append({
                        "kind": "outer_motion",
                        "from_roman": previous["roman"],
                        "to_roman": current["roman"],
                        "beat": round(current["beat"], 2),
                    })

        if (
            previous.get("bass_pitch") is not None
            and previous.get("bass_pitch") == current.get("bass_pitch")
            and sorted(previous["pitches"]) != sorted(current["pitches"])
        ):
            voice_leading_advice.append({
                "kind": "repeated_bass",
                "from_roman": previous["roman"],
                "to_roman": current["roman"],
                "beat": round(current["beat"], 2),
            })

    parallel_findings = []
    for previous, current in zip(slices, slices[1:]):
        prev_voices = sorted(previous["pitches"], reverse=True)
        curr_voices = sorted(current["pitches"], reverse=True)
        if len(prev_voices) != 4 or len(curr_voices) != 4:
            continue
        for upper in range(4):
            for lower in range(upper + 1, 4):
                old_class = abs(prev_voices[upper] - prev_voices[lower]) % 12
                new_class = abs(curr_voices[upper] - curr_voices[lower]) % 12
                upper_motion = curr_voices[upper] - prev_voices[upper]
                lower_motion = curr_voices[lower] - prev_voices[lower]
                if upper_motion * lower_motion > 0 and old_class == new_class and new_class in (0, 7):
                    interval = tr("harmony_parallel_fifth") if new_class == 7 else tr("harmony_parallel_octave")
                    current_positions = current.get("note_positions", [])
                    image_positions = []
                    if (
                        len(current_positions) == len(curr_voices)
                        and all(position is not None for _, position in current_positions)
                    ):
                        image_positions = [position for _, position in current_positions]
                    finding = {
                        "beat": round(current["beat"], 2),
                        "interval": interval,
                        "image_positions": [position for position in image_positions if position],
                    }
                    if finding not in parallel_findings:
                        parallel_findings.append(finding)

    ending = None
    known = [slice_ for slice_ in slices if slice_["chord"] is not None]
    if len(known) >= 2:
        previous_chord, last_chord = known[-2]["chord"], known[-1]["chord"]
        previous_degree, last_degree = previous_chord["degree"], last_chord["degree"]
        if previous_degree == 4 and last_degree == 0:
            ending = "harmony_cadence_authentic"
        elif previous_degree == 3 and last_degree == 0:
            ending = "harmony_cadence_plagal"
        elif previous_degree == 4 and last_degree == 5:
            ending = "harmony_cadence_deceptive"
    if ending is None and known and known[-1]["chord"]["degree"] == 4:
        ending = "harmony_cadence_half"
    return slices, parallel_findings, ending, voice_leading_advice


def piano_note(freq, duration, sample_rate):
    import numpy as np

    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate
    fundamental = (
        np.sin(2 * np.pi * freq * t)
        + 0.48 * np.sin(2 * np.pi * freq * 2 * t)
        + 0.22 * np.sin(2 * np.pi * freq * 3 * t)
        + 0.10 * np.sin(2 * np.pi * freq * 4 * t)
    )
    attack = np.minimum(1.0, t / 0.012)
    release = np.minimum(1.0, np.maximum(0.0, (duration - t) / 0.06))
    envelope = np.exp(-2.0 * t) * attack * release
    return fundamental * envelope


def synthesize_score(events, bpm):
    import numpy as np

    sample_rate = 22050
    seconds_per_beat = 60.0 / bpm
    end_beats = max(
        event["beat"] + event["duration_beats"] for event in events
    ) + 0.15
    audio = np.zeros(int(end_beats * seconds_per_beat * sample_rate), dtype=np.float32)

    for event in events:
        start = int(event["beat"] * seconds_per_beat * sample_rate)
        duration = max(0.12, event["duration_beats"] * seconds_per_beat * 0.92)
        for midi in event["upper"] + event["lower"]:
            freq = 440.0 * (2 ** ((midi - 69) / 12))
            note = piano_note(freq, duration, sample_rate) * 0.34
            stop = min(len(audio), start + len(note))
            if stop > start:
                audio[start:stop] += note[:stop - start]

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak * 0.88

    buffer = io.BytesIO()
    pcm = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def synthesize_victory_jingle():
    """Create a short, separate piano-style victory sound without changing score playback."""
    import numpy as np

    sample_rate = 22050
    audio = np.zeros(int(3.0 * sample_rate), dtype=np.float32)
    melody = [
        (0.00, 0.36, 72), (0.34, 0.36, 76), (0.68, 0.48, 79),
        (1.18, 0.36, 84), (1.52, 0.36, 79), (1.86, 0.42, 84),
        (2.30, 0.62, 88),
    ]
    for start_seconds, duration, midi in melody:
        start = int(start_seconds * sample_rate)
        freq = 440.0 * (2 ** ((midi - 69) / 12))
        note = piano_note(freq, duration, sample_rate) * 0.55
        stop = min(len(audio), start + len(note))
        audio[start:stop] += note[:stop - start]
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak * 0.82
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(np.int16(np.clip(audio, -1.0, 1.0) * 32767).tobytes())
    return buffer.getvalue()


def play_hidden_audio(audio_bytes):
    """Play a short success sound without showing an unnecessary audio control bar."""
    encoded_audio = base64.b64encode(audio_bytes).decode("ascii")
    components.html(
        f'<audio autoplay><source src="data:audio/wav;base64,{encoded_audio}" type="audio/wav"></audio>',
        height=1,
        scrolling=False,
    )


st.title(tr("harmony_title") if st.session_state.tutor_mode == "Harmony" else tr("title"))
st.markdown(
    tr("harmony_intro")
    if st.session_state.tutor_mode == "Harmony"
    else tr("intro")
)
st.info(tr("quality_tip"))
st.markdown(
    f'<div class="mobile-study-guide"><strong>{tr(sidebar_title_key)}</strong><br>'
    f'{tr(sidebar_text_key)}<br><a href="{sidebar_url}" target="_blank" '
    f'rel="noopener noreferrer">{tr(sidebar_link_key)}</a></div>',
    unsafe_allow_html=True,
)
if st.session_state.tutor_mode == "Harmony":
    with st.expander(tr("harmony_rules_title")):
        st.markdown(tr("harmony_rules"))

uploaded_files = st.file_uploader(
    tr("upload"),
    type=["png", "jpg", "jpeg", "pdf"],
    accept_multiple_files=True,
)

if "camera_open" not in st.session_state:
    st.session_state["camera_open"] = False

camera_photo = None
if st.session_state["camera_open"]:
    if st.button(tr("camera_close"), key="close_score_camera"):
        st.session_state["camera_open"] = False
        st.rerun()
    camera_photo = st.camera_input(tr("camera_capture"), resolution="1080p")
    if camera_photo is not None:
        try:
            captured = Image.open(io.BytesIO(camera_photo.getvalue())).convert("RGB")
            captured_buffer = io.BytesIO()
            captured.save(captured_buffer, format="PNG")
            st.session_state["camera_capture_bytes"] = captured_buffer.getvalue()
            st.session_state["camera_open"] = False
            st.rerun()
        except (UnidentifiedImageError, OSError):
            st.error(tr("invalid_image"))
else:
    st.caption(tr("camera_tip"))
    if st.button(tr("camera"), key="open_score_camera"):
        st.session_state["camera_open"] = True
        st.session_state.pop("camera_capture_bytes", None)
        st.rerun()

score_pages = []
for uploaded_file in uploaded_files or []:
    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".pdf":
        try:
            pages = render_pdf_pages(file_bytes)
            score_pages.extend(
                (f"{uploaded_file.name} — Page {page_number}", page_bytes, ".png")
                for page_number, page_bytes in enumerate(pages, start=1)
            )
        except Exception:
            st.error(f"{uploaded_file.name}: {tr('invalid_pdf')}")
    else:
        try:
            Image.open(io.BytesIO(file_bytes)).verify()
            score_pages.append((uploaded_file.name, file_bytes, suffix))
        except (UnidentifiedImageError, OSError):
            st.error(f"{uploaded_file.name}: {tr('invalid_image')}")

camera_capture_bytes = st.session_state.get("camera_capture_bytes")
if camera_capture_bytes:
    score_pages.append((tr("camera_score"), camera_capture_bytes, ".png"))

active_chat_digest = "general"
chat_context = {
    "mode": st.session_state.tutor_mode,
    "display_language": LANGUAGE,
    "exercise": None,
}

if score_pages:
    selected_index = st.selectbox(
        tr("select_score"),
        options=list(range(len(score_pages))),
        format_func=lambda index: score_pages[index][0],
    )
    score_name, file_bytes, image_suffix = score_pages[selected_index]
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    st.image(image, caption=score_name, use_container_width=True)
    digest = hashlib.sha256(score_name.encode("utf-8") + file_bytes).hexdigest()
    active_chat_digest = digest
    chat_context["exercise"] = {"name": score_name}
    bpm = st.slider(tr("tempo"), 40, 180, 100, key=f"tempo_{digest}")

    if st.button(tr("read_play"), type="primary", key=f"read_play_{digest}"):
        with st.spinner(tr("reading")):
            try:
                xml_text = homr_convert(file_bytes, image_suffix)
                events, detected_tempo, meter, total_beats = parse_musicxml(xml_text)
                st.session_state.setdefault("score_results", {})[digest] = (
                    events, detected_tempo, meter
                )
            except subprocess.TimeoutExpired:
                st.error(tr("timeout"))
            except Exception as error:
                st.error(tr("read_failed"))
                with st.expander(tr("technical_details")):
                    st.code(str(error)[-1200:])

    saved = st.session_state.get("score_results", {}).get(digest)
    if saved:
        events, detected_tempo, meter = saved
        chat_context["exercise"].update({
            "meter": f"{meter[0]}/{meter[1]}" if meter else None,
            "positions": len(events),
            "notes": [
                {
                    "beat": round(event["beat"] + 1, 3),
                    "upper": [midi_name(note) for note in event["upper"]],
                    "lower": [midi_name(note) for note in event["lower"]],
                }
                for event in events[:100]
            ],
        })
        st.success(tr("success", count=len(events)))
        if meter:
            st.caption(tr("meter", beats=meter[0], unit=meter[1]))
        st.caption(tr("extracted"))
        for event in events:
            upper = " + ".join(midi_name(n) for n in event["upper"]) or tr("rest")
            lower = " + ".join(midi_name(n) for n in event["lower"]) or tr("rest")
            st.write(f"{tr('upper')}: **{upper}**　|　{tr('lower')}: **{lower}**")
        st.audio(synthesize_score(events, bpm), format="audio/wav")

        if st.session_state.tutor_mode == "Counterpoint":
            species_codes = ["First", "Second", "Third", "Fourth", "Fifth"]
            species_labels = [tr(f"species_{code.lower()}") for code in species_codes]
            selected_species_label = st.selectbox(
                tr("species_label"), species_labels, key=f"species_{digest}"
            )
            selected_species = species_codes[species_labels.index(selected_species_label)]
            cantus_label = st.radio(
                tr("cantus_label"),
                [tr("upper_staff"), tr("lower_staff")],
                horizontal=True,
                key=f"cantus_{digest}",
            )
            cantus_voice = "upper" if cantus_label == tr("upper_staff") else "lower"
            chat_context["species"] = selected_species
            chat_context["cantus_staff"] = cantus_voice
            notes_confirmed = st.checkbox(
                tr("confirm_notes"), key=f"confirm_notes_{digest}"
            )

            if st.button(tr("analyze_button"), key=f"analyze_counterpoint_{digest}"):
                if not notes_confirmed:
                    st.warning(tr("confirm_notes_warning"))
                elif not meter:
                    st.error(tr("meter_missing"))
                else:
                    findings, aligned_positions = analyze_species(
                        events, meter, selected_species, cantus_voice
                    )
                    st.session_state.setdefault("counterpoint_reports", {})[digest] = (
                        selected_species, cantus_voice, findings, aligned_positions
                    )
                    if not findings:
                        st.success(tr("celebration"))
                        st.balloons()
                        play_hidden_audio(synthesize_victory_jingle())

            report = st.session_state.get("counterpoint_reports", {}).get(digest)
            if report and report[:2] == (selected_species, cantus_voice):
                _, _, findings, aligned_positions = report
                chat_context["counterpoint_findings"] = findings
                chat_context["aligned_positions"] = aligned_positions
                st.info(tr("review_note"))
                if findings:
                    st.warning(tr(
                        "analysis_found",
                        count=len(findings),
                        positions=aligned_positions,
                    ))
                    circled_positions = []
                    for finding in findings:
                        finding_kind = finding["kind"]
                        message_values = {
                            name: finding[name]
                            for name in ("expected", "actual", "interval")
                            if name in finding
                        }
                        message = tr(f"feedback_{finding_kind}", **message_values)
                        circled_positions.extend(finding.get("image_positions", []))
                        with st.container(border=True):
                            st.error(f"{tr('bar_beat', bar=finding['bar'], beat=finding['beat'])}: {message}")
                            with st.expander(tr("learning_mode")):
                                why_text = tr(f"why_{finding_kind}")
                                example_text = tr(f"example_{finding_kind}")
                                practice_text = tr(f"practice_{finding_kind}")
                                st.markdown(f"**{tr('learning_why')}** {why_text}")
                                st.markdown(f"**{tr('learning_example')}** {example_text}")
                                st.markdown(f"**{tr('learning_practice')}** {practice_text}")
                    annotated_score = annotate_score_notes(file_bytes, circled_positions)
                    if annotated_score:
                        annotated_image, _ = annotated_score
                        st.image(annotated_image, caption=score_name, use_container_width=True)
                        st.caption(tr("visual_hint"))
                    else:
                        st.info(tr("visual_missing"))
                else:
                    st.success(tr("analysis_clear"))
        elif st.session_state.tutor_mode == "Harmony":
            harmony_key_options = [
                (key_index, mode)
                for mode in HARMONY_MODES
                for key_index in range(len(HARMONY_KEYS))
            ]
            selected_harmony_key = st.selectbox(
                tr("harmony_key_label"),
                options=harmony_key_options,
                format_func=harmony_key_label,
                key=f"harmony_key_{digest}",
            )
            key_index, harmony_mode = selected_harmony_key
            tonic, _ = HARMONY_KEYS[key_index]
            chat_context["key"] = harmony_key_label(selected_harmony_key)
            notes_confirmed = st.checkbox(
                tr("confirm_notes"), key=f"harmony_confirm_notes_{digest}"
            )
            if st.button(tr("harmony_analyze"), key=f"analyze_harmony_{digest}"):
                if not notes_confirmed:
                    st.warning(tr("confirm_notes_warning"))
                else:
                    chords, parallel_findings, ending, voice_leading_advice = analyze_traditional_harmony(
                        events, tonic, harmony_mode
                    )
                    roman_labels, roman_ocr_error = read_roman_annotations(file_bytes, chords)
                    st.session_state.setdefault("harmony_reports_v2", {})[digest] = (
                        selected_harmony_key, chords, parallel_findings, ending,
                        voice_leading_advice, roman_labels, roman_ocr_error,
                    )

            harmony_report = st.session_state.get("harmony_reports_v2", {}).get(digest)
            if (
                harmony_report
                and len(harmony_report) == 7
                and harmony_report[0] == selected_harmony_key
            ):
                (
                    _, chords, parallel_findings, ending, voice_leading_advice,
                    roman_labels, roman_ocr_error,
                ) = harmony_report
                chat_context["harmony_analysis"] = {
                    "chords": [
                        {
                            "beat": round(chord_slice["beat"] + 1, 3),
                            "label": chord_slice["label"],
                            "roman": chord_slice["roman"],
                            "figure": chord_slice["figure"],
                        }
                        for chord_slice in chords
                        if chord_slice["chord"] is not None
                    ],
                    "parallel_warnings": parallel_findings,
                    "voice_leading_advice": voice_leading_advice,
                    "ending": ending,
                }
                written_tokens = [item["label"] for item in roman_labels]
                scored_positions = [chord_slice for chord_slice in chords if chord_slice["pitches"]]
                try:
                    image_width = Image.open(io.BytesIO(file_bytes)).width
                except (UnidentifiedImageError, OSError):
                    image_width = 0
                roman_pairs, unmatched_labels, unmatched_chords = match_roman_tokens_to_chords(
                    written_tokens, roman_labels, chords, image_width
                )
                roman_mismatch_beats = {
                    round(chord_slice["beat"], 4)
                    for pair_index, (_, written, chord_slice) in enumerate(roman_pairs)
                    if pair_index < len(roman_labels)
                    and roman_labels[pair_index].get("confidence", 0) >= 0.55
                    and roman_label_check(written, chord_slice) == "mismatch"
                }
                st.info(tr("harmony_report_note"))
                if not any(chord_slice["chord"] for chord_slice in chords):
                    st.warning(tr("harmony_no_events"))
                else:
                    st.subheader(tr("harmony_chords_title"))
                    for chord_slice in chords:
                        beat_label = f"{chord_slice['beat'] + 1:g}"
                        if chord_slice["chord"] is None:
                            chord_text = tr("harmony_unclear_chord")
                        else:
                            chord_text = tr(
                                "harmony_chord_line",
                                beat=beat_label,
                                name=chord_slice["label"],
                                roman=chord_slice["roman"],
                                figure=chord_slice["figure"],
                                bass=chord_slice["bass_name"],
                            )
                        if round(chord_slice["beat"], 4) in roman_mismatch_beats:
                            st.write(chord_text)
                            st.markdown(
                                "<div aria-label='Detected mismatch' style='height:0; "
                                "border-top:4px solid #dc2626; width:100%; margin-top:-8px; "
                                "margin-bottom:8px;'></div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.write(chord_text)
                        if chord_slice["chord"] is not None:
                            st.caption(tr(
                                "harmony_function",
                                function=tr(chord_slice["function"]),
                            ))
                    st.caption(tr("harmony_roman_note"))
                    if roman_ocr_error:
                        st.caption(tr("harmony_ocr_unavailable"))
                    ocr_sequence = " ".join(item["label"] for item in roman_labels)
                    st.caption(tr(
                        "harmony_ocr_read_labels",
                        labels=ocr_sequence or tr("harmony_ocr_no_labels"),
                    ))
                    roman_mismatch_positions = []
                    if roman_ocr_error:
                        st.warning(tr("harmony_ocr_unavailable"))
                    elif not written_tokens:
                        st.warning(tr("harmony_ocr_no_labels"))
                    elif written_tokens and not roman_pairs:
                        st.warning(tr(
                            "harmony_roman_count_mismatch",
                            labels=len(written_tokens),
                            chords=len(scored_positions),
                        ))
                    elif written_tokens:
                        roman_mismatches = []
                        low_confidence_labels = [
                            label for label in roman_labels
                            if label.get("confidence", 0) < 0.55
                        ]
                        for pair_index, (position_index, written, chord_slice) in enumerate(roman_pairs):
                            if pair_index < len(roman_labels) and roman_labels[pair_index].get("confidence", 0) < 0.55:
                                continue
                            derived_roman = chord_slice.get("roman")
                            derived_figure = chord_slice.get("figure")
                            written_roman, written_figure = split_roman_and_figure(written)
                            check_status = roman_label_check(written, chord_slice)
                            if check_status == "review":
                                if not derived_roman:
                                    st.warning(tr(
                                        "harmony_roman_unreadable",
                                        position=position_index,
                                        written=written,
                                    ))
                                else:
                                    st.warning(tr(
                                        "harmony_inversion_uncertain",
                                        position=position_index,
                                    ))
                                continue
                            if check_status == "mismatch":
                                derived_text = (
                                    f"{derived_roman} ({derived_figure})"
                                    if derived_roman else "?"
                                )
                                roman_wrong = (
                                    not written_roman or not derived_roman
                                    or (written_roman[:-1] if written_roman.endswith("7") else written_roman)
                                    != (canonical_roman_label(derived_roman)[:-1] if canonical_roman_label(derived_roman).endswith("7") else canonical_roman_label(derived_roman))
                                )
                                inversion_wrong = bool(written_figure) and not figures_match(written_figure, derived_figure)
                                message_key = "harmony_inversion_mismatch" if inversion_wrong and not roman_wrong else "harmony_roman_mismatch"
                                roman_mismatches.append(tr(
                                    message_key,
                                    position=position_index,
                                    written=written,
                                    derived=derived_text,
                                ))
                                chord_note_positions = [
                                    pos for _, pos in chord_slice.get("note_positions", [])
                                    if pos
                                ]
                                roman_mismatch_positions.extend(chord_note_positions)
                                # If HOMR supplied no note coordinates, at least mark
                                # the printed Roman label that triggered this finding.
                                if not chord_note_positions and pair_index < len(roman_labels):
                                    label_position = roman_labels[pair_index]
                                    if label_position.get("x") is not None and label_position.get("y") is not None:
                                        roman_mismatch_positions.append((label_position["x"], label_position["y"]))
                        if low_confidence_labels:
                            st.warning(tr("harmony_ocr_review"))
                        if roman_mismatches:
                            for mismatch in roman_mismatches:
                                st.error(mismatch)
                            annotated_mismatch = annotate_score_notes(
                                file_bytes,
                                roman_mismatch_positions,
                                enclose_group=True,
                            )
                            if annotated_mismatch:
                                mismatch_image, _ = annotated_mismatch
                                st.image(
                                    mismatch_image,
                                    caption=score_name,
                                    use_container_width=True,
                                )
                        if unmatched_labels or unmatched_chords:
                            st.warning(tr(
                                "harmony_roman_partial_comparison",
                                matches=len(roman_pairs),
                                labels=unmatched_labels,
                                chords=unmatched_chords,
                            ))
                        elif not roman_mismatches and not low_confidence_labels and not unmatched_labels and not unmatched_chords:
                            st.info(tr("harmony_roman_match"))
                    if voice_leading_advice:
                        st.subheader(tr("harmony_voice_leading"))
                        for advice in voice_leading_advice:
                            if advice["kind"] == "common_tone":
                                advice_text = tr(
                                    "harmony_common_tone_advice",
                                    from_roman=advice["from_roman"],
                                    to_roman=advice["to_roman"],
                                    note=advice["note"],
                                )
                            elif advice["kind"] == "outer_motion":
                                advice_text = tr(
                                    "harmony_outer_motion_advice",
                                    from_roman=advice["from_roman"],
                                    to_roman=advice["to_roman"],
                                )
                            else:
                                advice_text = tr("harmony_repeated_bass_note")
                            st.info(advice_text)
                    st.caption(tr("harmony_parallel_note"))
                    if parallel_findings:
                        st.warning(tr("harmony_review"))
                        harmony_circled_positions = []
                        for finding in parallel_findings:
                            beat = finding["beat"]
                            interval = finding["interval"]
                            harmony_circled_positions.extend(finding["image_positions"])
                            with st.container(border=True):
                                st.error(tr(
                                    "harmony_parallel_feedback",
                                    interval=interval,
                                    beat=beat + 1,
                                ))
                                with st.expander(tr("learning_mode")):
                                    st.markdown(f"**{tr('learning_why')}** {tr('harmony_parallel_why')}")
                                    st.markdown(f"**{tr('learning_example')}** {tr('harmony_parallel_example')}")
                                    st.markdown(f"**{tr('learning_practice')}** {tr('harmony_parallel_practice')}")
                        annotated_score = annotate_score_notes(
                            file_bytes,
                            harmony_circled_positions,
                            enclose_group=True,
                        )
                        if annotated_score:
                            annotated_image, _ = annotated_score
                            st.image(annotated_image, caption=score_name, use_container_width=True)
                            st.caption(tr("visual_hint"))
                        else:
                            st.info(tr("visual_missing"))
                    else:
                        st.info(tr("harmony_clean"))
                st.markdown(
                    f"**{tr('harmony_cadence_label')}:** "
                    f"{tr(ending) if ending else tr('harmony_cadence_none')}"
                )

if st.session_state.tutor_mode != "Harmony":
    st.divider()
    st.subheader(tr("analysis"))
    st.info(tr("analysis_soon"))
st.link_button(
    tr("share_feedback"),
    "https://forms.cloud.microsoft/r/grdM6cSGR8",
)
st.markdown(f'<div class="app-footer">{tr("footer")}</div>', unsafe_allow_html=True)

assistant_title = tr(
    "ai_title_harmony" if is_harmony_mode else "ai_title_counterpoint"
)
ai_greeting = tr(
    "ai_greeting_harmony" if is_harmony_mode else "ai_greeting_counterpoint"
)
chat_history_key = f"ai_chat_history_{st.session_state.tutor_mode}_{active_chat_digest}"
chat_input_version_key = (
    f"ai_chat_input_version_{st.session_state.tutor_mode}_{active_chat_digest}"
)
st.session_state.setdefault(chat_input_version_key, 0)
if st.session_state.get("ai_chat_open", False):
    with st.container(key="ai_chat_panel"):
        header_left, header_right = st.columns([5, 1])
        with header_left:
            st.subheader(assistant_title)
        with header_right:
            if st.button("×", key="ai_chat_close", help="Close chat"):
                st.session_state["ai_chat_open"] = False
                st.rerun()

        if chat_context["exercise"] is None:
            st.caption(tr("ai_no_context"))

        messages = st.session_state.setdefault(
            chat_history_key,
            [{"role": "assistant", "content": ai_greeting}],
        )
        old_greetings = {
            "Hello! Ask me about this exercise or a music-theory topic.",
            "أهلًا! اسألني عن التمرين الحالي أو عن أي موضوع موسيقي.",
        }
        if (
            len(messages) == 1
            and messages[0].get("role") == "assistant"
            and messages[0].get("content") in old_greetings
        ):
            messages[0]["content"] = ai_greeting
        for message in messages:
            avatar = ai_avatar_url if message["role"] == "assistant" else "🧑‍🎓"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

        if st.button(tr("ai_clear"), key="ai_chat_new"):
            st.session_state[chat_history_key] = [
                {"role": "assistant", "content": ai_greeting}
            ]
            st.session_state[chat_input_version_key] += 1
            st.rerun()

        prompt = st.chat_input(
            tr("ai_placeholder"),
            key=(
                f"ai_chat_input_{st.session_state.tutor_mode}_"
                f"{active_chat_digest}_{st.session_state[chat_input_version_key]}"
            ),
            max_chars=1500,
            submit_mode="disable",
        )
        # Apply these styles after Streamlit creates its bottom-docked chat input.
        st.html(
            """
            <style>
              div.stChatInputContainer > div {
                background: #24364b !important;
                border: 1px solid #9eb2c7 !important;
                border-radius: 12px !important;
              }
              textarea[data-testid="stChatInput"],
              textarea[data-testid="stChatInputTextArea"] {
                background: transparent !important;
                color: #ffffff !important;
                -webkit-text-fill-color: #ffffff !important;
                caret-color: #ffffff !important;
              }
              textarea[data-testid="stChatInput"]::placeholder,
              textarea[data-testid="stChatInputTextArea"]::placeholder {
                color: #d6e1ed !important;
                -webkit-text-fill-color: #d6e1ed !important;
                opacity: 1 !important;
              }
              div.stChatInputContainer button,
              button[data-testid="stChatInputSubmitButton"] {
                background: #285f8f !important;
                color: #ffffff !important;
                border-color: #285f8f !important;
              }
            </style>
            """
        )
        if prompt:
            messages.append({"role": "user", "content": prompt})
            with st.spinner(tr("ai_thinking")):
                try:
                    if not ai_provider_is_configured():
                        missing_key_text = (
                            tr("ai_missing_openai")
                            if ai_provider_name() == "openai"
                            else tr("ai_missing_gemini")
                        )
                        reply = f"{tr('ai_config_missing')}\n\n{missing_key_text}"
                    else:
                        reply = generate_ai_reply(
                            mode=st.session_state.tutor_mode,
                            language=LANGUAGE,
                            history=messages,
                            score_context=json.dumps(
                                chat_context,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        )
                except Exception as error:
                    error_detail = type(error).__name__
                    missing_package = getattr(error, "name", None)
                    if missing_package:
                        error_detail += f": missing package {missing_package}"
                    status_code = getattr(error, "status_code", None)
                    if status_code is None:
                        status_code = getattr(error, "code", None)
                    if status_code:
                        error_detail += f" (status {status_code})"
                    reply = f"{tr('ai_provider_error')}\n\n`{error_detail}`"
            messages.append({"role": "assistant", "content": reply})
            st.session_state[chat_history_key] = messages[-13:]
            st.session_state[chat_input_version_key] += 1
            st.rerun()
