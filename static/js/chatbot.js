const CHAT_HISTORY_KEY = 'akshayaPlantChatHistoryV2';
const CHAT_SOUND_KEY = 'akshayaPlantChatSound';
let lastVoiceInput = false;

const INTENT_LABELS = {
    greeting: 'sapaan',
    payment: 'pembayaran',
    order_help: 'pemesanan',
    disease: 'penyakit',
    compare: 'perbandingan',
    plant_care: 'perawatan',
    recommendation: 'rekomendasi',
    reminder: 'pengingat',
    admin_help: 'admin',
    empty: 'kosong',
    general: 'umum'
};

function escapeHTML(value){
    return String(value || '').replace(/[&<>'"]/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[char]));
}

function getChatHistory(){
    try { return JSON.parse(localStorage.getItem(CHAT_HISTORY_KEY)) || []; }
    catch(e){ return []; }
}

function saveChatHistory(history){
    localStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(history.slice(-40)));
}

function isSoundEnabled(){
    const value = localStorage.getItem(CHAT_SOUND_KEY);
    return value === null ? true : value === 'true';
}

function setChatStatus(text){
    const status = document.getElementById('chatStatus');
    if(status) status.textContent = text;
}

function formatCardPrice(value){
    if(value === null || value === undefined || value === '' || Number.isNaN(Number(value)) || Number(value) <= 0){
        return 'Informasi harga belum tersedia';
    }
    return `Rp${Number(value).toLocaleString('id-ID')}`;
}

function renderPlantCards(cards){
    if(!cards || !cards.length) return '';
    return `<div class="chat-card-grid">${cards.map(card => {
        const priceValid = card.price !== null && card.price !== undefined && !Number.isNaN(Number(card.price)) && Number(card.price) > 0;
        return `
        <article class="chat-plant-card">
            <div class="chat-plant-emoji">${card.image_url ? `<img src="${escapeHTML(card.image_url)}" alt="${escapeHTML(card.name)}">` : escapeHTML(card.emoji || '🌿')}</div>
            <div class="chat-plant-info">
                <strong>${escapeHTML(card.name)}</strong>
                <small>${escapeHTML(card.category || 'Tanaman')} • ${escapeHTML(formatCardPrice(card.price))}</small>
                <span>${escapeHTML(card.subtitle || 'Perawatan mudah')}</span>
                <div class="chat-card-actions">
                    <a href="${escapeHTML(card.url || `/plant/${card.id}`)}">Detail</a>
                    ${priceValid ? `<button type="button" class="chat-add-cart" data-id="${escapeHTML(card.id)}" data-name="${escapeHTML(card.name)}" data-price="${escapeHTML(card.price)}" data-emoji="${escapeHTML(card.emoji || '🌿')}" data-image="${escapeHTML(card.image_url || '')}" data-stock="${escapeHTML(card.stock || 99)}">Tambah</button>` : ''}
                </div>
            </div>
        </article>
    `;
    }).join('')}</div>`;
}

function appendChatMessage(text, type, options = {}){
    const box = document.getElementById('chatMessages');
    if(!box) return;
    const div = document.createElement('div');
    div.className = type === 'user' ? 'user-msg' : 'bot-msg rich-msg';
    div.innerHTML = type === 'user'
        ? escapeHTML(text)
        : `<span>${escapeHTML(text)}</span>${renderPlantCards(options.cards || [])}`;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;

    if(!options.skipSave){
        const history = getChatHistory();
        history.push({text, type, cards: options.cards || []});
        saveChatHistory(history);
    }
}

function addTypingIndicator(){
    const box = document.getElementById('chatMessages');
    if(!box) return null;
    const div = document.createElement('div');
    div.className = 'bot-msg typing-msg';
    div.innerHTML = '<span></span><span></span><span></span>';
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
    setChatStatus('Menyiapkan jawaban...');
    return div;
}

function renderSuggestions(suggestions){
    const wrap = document.getElementById('chatSuggestions');
    if(!wrap) return;
    const clean = (suggestions && suggestions.length ? suggestions : [
        'Rekomendasi tanaman untuk pemula', 'Tanaman di bawah Rp50.000', 'Mengapa daun menguning?'
    ]).slice(0, 5);
    wrap.innerHTML = clean.map(q => `<button type="button" data-question="${escapeHTML(q)}">${escapeHTML(q)}</button>`).join('');
}

async function sendChatMessage(message, options = {}){
    const clean = (message || '').trim();
    if(!clean) return;

    if(options.fromVoice) lastVoiceInput = true;
    appendChatMessage(clean, 'user');

    const input = document.getElementById('chatInput');
    if(input) input.value = '';

    const typing = addTypingIndicator();
    try{
        const res = await fetch('/chatbot', {
            method:'POST',
            headers:{'Content-Type':'application/json'},
            body:JSON.stringify({message:clean})
        });
        const data = await res.json();
        if(typing) typing.remove();
        const label = INTENT_LABELS[data.intent] || 'umum';
        setChatStatus(`Topik: ${label} • siap membantu`);
        appendChatMessage(data.reply || 'Maaf, saya belum dapat menyiapkan jawaban. Silakan coba lagi.', 'bot', {cards:data.cards || []});
        renderSuggestions(data.suggestions || []);
        if(isSoundEnabled() || lastVoiceInput){
            speakText(data.speak || data.reply || '');
        }
        lastVoiceInput = false;
    }catch(err){
        if(typing) typing.remove();
        setChatStatus('Gangguan koneksi');
        appendChatMessage('Maaf, koneksi ke asisten gagal. Pastikan server Flask Anda sedang berjalan.', 'bot');
    }
}

function getIndonesianVoice(){
    if(!('speechSynthesis' in window)) return null;
    const voices = window.speechSynthesis.getVoices() || [];
    return voices.find(v => (v.lang || '').toLowerCase() === 'id-id')
        || voices.find(v => (v.lang || '').toLowerCase().startsWith('id'))
        || null;
}

function prepareIndonesianSpeech(text){
    return String(text || '')
        .replace(/Rp\.?\s*([\d.]+)/gi, (_, num) => `${num.replace(/\./g, '')} rupiah`)
        .replace(/IDR\s*([\d.]+)/gi, (_, num) => `${num.replace(/\./g, '')} rupiah`)
        .replace(/₹/g, 'rupiah ')
        .replace(/\s+/g, ' ')
        .trim();
}

function speakText(text){
    if(!('speechSynthesis' in window) || !text) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(prepareIndonesianSpeech(text));
    utter.lang = 'id-ID';
    const indoVoice = getIndonesianVoice();
    if(indoVoice) utter.voice = indoVoice;
    utter.rate = 0.98;
    utter.pitch = 1;
    window.speechSynthesis.speak(utter);
}

function updateSoundButton(){
    const btn = document.getElementById('soundBtn');
    if(!btn) return;
    btn.textContent = isSoundEnabled() ? '🔊' : '🔇';
    btn.title = isSoundEnabled() ? 'Balasan suara AKTIF (Bahasa Indonesia)' : 'Balasan suara NONAKTIF';
}

function setupVoiceAssistant(){
    const voiceBtn = document.getElementById('voiceBtn');
    const input = document.getElementById('chatInput');
    if(!voiceBtn) return;

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if(!SpeechRecognition){
        voiceBtn.title = 'Fitur pengenalan suara tidak didukung di browser ini';
        voiceBtn.addEventListener('click', () => appendChatMessage('Fitur suara belum didukung di browser ini. Gunakan Google Chrome atau ketik pertanyaan Anda.', 'bot'));
        return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = 'id-ID';
    recognition.interimResults = true;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;

    voiceBtn.addEventListener('click', function(){
        try{
            voiceBtn.classList.add('listening');
            setChatStatus('Mendengarkan... silakan berbicara (Bahasa Indonesia)');
            recognition.start();
        }catch(e){
            voiceBtn.classList.remove('listening');
            setChatStatus('Online • perawatan, belanja & cek penyakit');
        }
    });

    recognition.onresult = function(event){
        let interim = '';
        let finalText = '';
        for(let i = event.resultIndex; i < event.results.length; i++){
            const transcript = event.results[i][0].transcript;
            if(event.results[i].isFinal) finalText += transcript;
            else interim += transcript;
        }
        if(input) input.value = finalText || interim;
        if(interim && !finalText) setChatStatus('Memproses suara Anda...');
        if(finalText.trim()) sendChatMessage(finalText, {fromVoice:true});
    };

    recognition.onerror = function(event){
        let msg = 'Suara tidak terdengar jelas. Silakan coba lagi atau ketik pertanyaan Anda.';
        if(event && event.error === 'not-allowed'){
            msg = 'Izin mikrofon ditolak. Aktifkan akses mikrofon di browser Anda untuk menggunakan fitur suara.';
        } else if(event && event.error === 'no-speech'){
            msg = 'Tidak ada suara yang terdeteksi. Silakan tekan tombol mikrofon dan mulai berbicara.';
        }
        appendChatMessage(msg, 'bot');
    };

    recognition.onend = function(){
        voiceBtn.classList.remove('listening');
        setChatStatus('Online • perawatan, belanja & cek penyakit');
    };
}

function loadPreviousChat(){
    const history = getChatHistory();
    const box = document.getElementById('chatMessages');
    if(!box || !history.length) return;
    box.innerHTML = '';
    history.forEach(item => appendChatMessage(item.text, item.type, {cards:item.cards || [], skipSave:true}));
}

async function clearChat(){
    localStorage.removeItem(CHAT_HISTORY_KEY);
    try{ await fetch('/chatbot/reset', {method:'POST'}); }catch(e){}
    const box = document.getElementById('chatMessages');
    if(box){
        box.innerHTML = '';
        appendChatMessage('Percakapan dibersihkan. Tanyakan apa saja seputar tanaman, perawatan, penyakit daun, keranjang, atau pembayaran.', 'bot');
    }
    renderSuggestions(['Rekomendasi tanaman untuk pemula', 'Tanaman di bawah Rp50.000', 'Mengapa daun menguning?']);
}

document.addEventListener('DOMContentLoaded', function(){
    const toggle = document.getElementById('chatToggle');
    const panel = document.getElementById('chatPanel');
    const close = document.getElementById('closeChat');
    const form = document.getElementById('chatForm');
    const soundBtn = document.getElementById('soundBtn');
    const clearBtn = document.getElementById('clearChat');

    if('speechSynthesis' in window && typeof window.speechSynthesis.onvoiceschanged !== 'undefined'){
        window.speechSynthesis.onvoiceschanged = getIndonesianVoice;
    }

    loadPreviousChat();
    updateSoundButton();

    if(toggle && panel) toggle.addEventListener('click', () => {
        panel.classList.toggle('open');
        if(panel.classList.contains('open')){
            const input = document.getElementById('chatInput');
            setTimeout(() => input && input.focus(), 150);
        }
    });
    if(close && panel) close.addEventListener('click', () => panel.classList.remove('open'));
    if(form) form.addEventListener('submit', function(e){
        e.preventDefault();
        sendChatMessage(document.getElementById('chatInput').value);
    });
    if(soundBtn) soundBtn.addEventListener('click', function(){
        localStorage.setItem(CHAT_SOUND_KEY, String(!isSoundEnabled()));
        updateSoundButton();
    });
    if(clearBtn) clearBtn.addEventListener('click', clearChat);

    document.addEventListener('click', function(e){
        const suggestion = e.target.closest('#chatSuggestions button');
        if(suggestion){
            sendChatMessage(suggestion.dataset.question || suggestion.textContent);
            return;
        }
        const addBtn = e.target.closest('.chat-add-cart');
        if(addBtn && typeof addToCart === 'function'){
            addToCart({
                id:addBtn.dataset.id,
                name:addBtn.dataset.name,
                price:addBtn.dataset.price,
                emoji:addBtn.dataset.emoji,
                image_url:addBtn.dataset.image || '',
                stock:addBtn.dataset.stock
            });
            appendChatMessage(`${addBtn.dataset.name} berhasil ditambahkan ke keranjang. Anda dapat melanjutkan belanja atau langsung ke pembayaran.`, 'bot');
            renderSuggestions(['Bantuan checkout', 'Metode pembayaran', 'Lihat tanaman serupa']);
        }
    });

    setupVoiceAssistant();
});
