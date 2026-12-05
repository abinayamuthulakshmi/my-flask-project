/**
 * AgriSmart AI shared UI helpers: animated counters & Tamil/English Web Speech API.
 */

document.addEventListener("DOMContentLoaded", () => {
    // Animated statistics counters on homepage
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
 * Speak text aloud using browser SpeechSynthesis (supports Tamil 'ta-IN' and English 'en-IN').
 */
window.agriSpeak = function (text, lang) {
    if (!("speechSynthesis" in window)) {
        alert("Voice playback is not supported in this browser.");
        return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = lang === "ta" ? "ta-IN" : "en-IN";
    utterance.rate = 0.95;

    const voices = window.speechSynthesis.getVoices();
    const preferred = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(lang === "ta" ? "ta" : "en"));
    if (preferred) utterance.voice = preferred;
    window.speechSynthesis.speak(utterance);
};

window.agriStopSpeech = function () {
    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }
};

/**
 * Start SpeechRecognition voice input in Tamil or English and populate an input element.
 */
window.agriStartVoiceInput = function (inputEl, lang, onResultCallback) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        alert(lang === "ta"
            ? "இந்த உலாவியில் குரல் உள்ளீடு ஆதரிக்கப்படவில்லை. Chrome அல்லது Edge பயன்படுத்தவும்."
            : "Voice input is not supported in this browser. Please try Chrome or Edge.");
        return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = lang === "ta" ? "ta-IN" : "en-IN";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        if (inputEl) inputEl.value = transcript;
        if (typeof onResultCallback === "function") onResultCallback(transcript);
    };
    recognition.onerror = () => {
        alert(lang === "ta" ? "குரலைப் பதிவு செய்ய முடியவில்லை. மீண்டும் முயற்சிக்கவும்." : "Could not capture voice. Please try again.");
    };
    recognition.start();
};

