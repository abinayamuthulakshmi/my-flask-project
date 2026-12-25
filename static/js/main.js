/**
 * AgriSmart AI shared UI helpers: PWA registration, animated counters & EN/TA/HI Web Speech API.
 */

let _cachedVoices = [];

function _refreshVoices() {
    if ("speechSynthesis" in window) {
        _cachedVoices = window.speechSynthesis.getVoices() || [];
    }
}

if ("speechSynthesis" in window) {
    _refreshVoices();
    window.speechSynthesis.onvoiceschanged = _refreshVoices;
}

function _getSpeechLocale(lang) {
    if (lang === "ta") return "ta-IN";
    if (lang === "hi") return "hi-IN";
    return "en-IN";
}

function _showVoiceToast(message, isError = false) {
    let toast = document.getElementById("agriVoiceToast");
    if (!toast) {
        toast = document.createElement("div");
        toast.id = "agriVoiceToast";
        toast.style.cssText = "position:fixed;bottom:20px;right:20px;z-index:1080;max-width:340px;";
        document.body.appendChild(toast);
    }
    toast.className = `alert ${isError ? "alert-warning" : "alert-success"} shadow-lg rounded-3 py-2 px-3 small mb-0`;
    toast.textContent = message;
    toast.classList.remove("d-none");
    clearTimeout(window._voiceToastTimer);
    window._voiceToastTimer = setTimeout(() => toast.classList.add("d-none"), 4500);
}

document.addEventListener("DOMContentLoaded", () => {
    if ("serviceWorker" in navigator) {
        navigator.serviceWorker.register("/sw.js").catch(() => {});
    }

    const counters = document.querySelectorAll("[data-count]");
    if (counters.length > 0) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (!entry.isIntersecting) return;
                const el = entry.target;
                const target = parseInt(el.getAttribute("data-count") || "0", 10);
                const suffix = el.getAttribute("data-suffix") || "";
                let current = 0;
                const step = Math.max(1, Math.ceil(target / 28));
                const timer = setInterval(() => {
                    current += step;
                    if (current >= target) {
                        el.textContent = `${target}${suffix}`;
                        clearInterval(timer);
                    } else {
                        el.textContent = `${current}${suffix}`;
                    }
                }, 30);
                observer.unobserve(el);
            });
        }, { threshold: 0.3 });

        counters.forEach((c) => observer.observe(c));
    }
});

/**
 * Speak text aloud in English ('en-IN'), Tamil ('ta-IN'), or Hindi ('hi-IN').
 */
window.agriSpeak = function (text, lang) {
    if (!("speechSynthesis" in window)) {
        _showVoiceToast("Voice playback is not supported in this browser.", true);
        return;
    }
    const cleanText = String(text || "").replace(/[*•#`]/g, " ").replace(/\s+/g, " ").trim();
    if (!cleanText) return;

    window.speechSynthesis.cancel();
    _refreshVoices();

    const locale = _getSpeechLocale(lang);
    const shortLang = locale.slice(0, 2).toLowerCase();
    const preferred =
        _cachedVoices.find((v) => v.lang && v.lang.toLowerCase() === locale.toLowerCase()) ||
        _cachedVoices.find((v) => v.lang && v.lang.toLowerCase().startsWith(shortLang));

    // Split into <= 200-char chunks so Chrome/Edge never cuts off long utterances
    const chunks = cleanText.match(/[^.!?।\n]{1,180}[.!?।\n]?/g) || [cleanText];
    let idx = 0;

    function speakNext() {
        if (idx >= chunks.length) return;
        const utter = new SpeechSynthesisUtterance(chunks[idx].trim());
        utter.lang = locale;
        utter.rate = 0.94;
        if (preferred) utter.voice = preferred;
        window._activeAgriUtterance = utter;

        utter.onend = () => {
            idx += 1;
            speakNext();
        };
        utter.onerror = () => {
            _showVoiceToast(
                lang === "ta"
                    ? "உங்கள் உலாவியில் தமிழ் குரல் தொகுப்பு (ta-IN) இல்லை எனில் Microsoft Edge பயன்படுத்தவும்."
                    : (lang === "hi"
                        ? "यदि आपके ब्राउज़र में हिन्दी आवाज़ उपलब्ध नहीं है, तो कृपया Microsoft Edge उपयोग करें।"
                        : "Voice playback interrupted. Try Chrome or Edge."),
                true
            );
        };
        window.speechSynthesis.speak(utter);
        if (window.speechSynthesis.paused) {
            window.speechSynthesis.resume();
        }
    }

    const label = lang === "ta" ? "தமிழ் குரல்" : (lang === "hi" ? "हिन्दी आवाज़" : "English Voice");
    _showVoiceToast(`🔊 ${label}${preferred ? "" : " (Browser Default)"}`);
    speakNext();
};

window.agriStopSpeech = function () {
    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }
};

/**
 * Start SpeechRecognition voice input in English, Tamil, or Hindi.
 */
window.agriStartVoiceInput = function (inputEl, lang, onResultCallback) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        _showVoiceToast(
            lang === "ta"
                ? "குரல் உள்ளீட்டிற்கு Chrome அல்லது Edge பயன்படுத்தவும்."
                : (lang === "hi" ? "वॉइस इनपुट के लिए Chrome या Edge का उपयोग करें।" : "Use Chrome or Edge for microphone voice input."),
            true
        );
        return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = _getSpeechLocale(lang);
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    _showVoiceToast(
        lang === "ta" ? "🎙️ தமிழில் பேசுங்கள்..." : (lang === "hi" ? "🎙️ हिन्दी में बोलिए..." : "🎙️ Listening in English...")
    );

    recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        if (inputEl) inputEl.value = transcript;
        _showVoiceToast(`✓ "${transcript}"`);
        if (typeof onResultCallback === "function") onResultCallback(transcript);
    };
    recognition.onerror = (ev) => {
        _showVoiceToast(
            lang === "ta"
                ? `குரல் பதிவு தோல்வி (${ev.error}). மைக் அனுமதியைச் சரிபார்க்கவும்.`
                : (lang === "hi" ? `माइक त्रुटि (${ev.error}). कृपया अनुमति जांचें।` : `Mic error (${ev.error}). Check microphone permission.`),
            true
        );
    };
    recognition.start();
};
