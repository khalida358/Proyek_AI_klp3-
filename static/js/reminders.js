const REMINDER_KEY = 'akshayaPlantReminders';

function escapeReminderHTML(value){
    return String(value || '').replace(/[&<>'"]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[ch]));
}

function getReminders(){
    try{ return JSON.parse(localStorage.getItem(REMINDER_KEY)) || []; }
    catch(e){ return []; }
}

function saveReminder(){
    const plantInput = document.getElementById('reminderPlant');
    const dateInput = document.getElementById('reminderDate');
    const plant = (plantInput ? plantInput.value : '').trim();
    const date = dateInput ? dateInput.value : '';
    if(!plant || !date){
        alert('Mohon masukkan nama tanaman dan tanggal pengingat.');
        return;
    }
    const reminders = getReminders();
    reminders.push({plant, date});
    localStorage.setItem(REMINDER_KEY, JSON.stringify(reminders));
    if(plantInput) plantInput.value = '';
    if(dateInput) dateInput.value = '';
    renderReminders();
}

function renderReminders(){
    const list = document.getElementById('reminderList');
    if(!list) return;
    const reminders = getReminders();
    list.innerHTML = reminders.length
        ? reminders.map((r, i) => `
            <div class="reminder-item">
                <span>💧 <strong>${escapeReminderHTML(r.plant)}</strong> — jadwal siram pada <strong>${escapeReminderHTML(r.date)}</strong></span>
                <button type="button" onclick="deleteReminder(${i})">Hapus</button>
            </div>
        `).join('')
        : '<p class="muted">Belum ada pengingat penyiraman yang disimpan.</p>';
}

function deleteReminder(index){
    const reminders = getReminders();
    reminders.splice(index, 1);
    localStorage.setItem(REMINDER_KEY, JSON.stringify(reminders));
    renderReminders();
}

document.addEventListener('DOMContentLoaded', renderReminders);
