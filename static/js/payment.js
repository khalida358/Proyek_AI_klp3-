function renderCheckoutPreview(){
    const list = document.getElementById('checkoutItems');
    if(!list) return;
    const cart = getCart();
    if(cart.length === 0){
        list.innerHTML = '<p class="muted">Keranjang Anda masih kosong. Silakan tambahkan tanaman terlebih dahulu sebelum melakukan pembayaran.</p>';
    } else {
        list.innerHTML = cart.map(item => `<div class="checkout-mini"><span>${item.name} × ${item.quantity}</span><strong>${currency(item.price * item.quantity)}</strong></div>`).join('');
    }
    const t = totals();
    document.getElementById('checkoutSubtotal').textContent = currency(t.subtotal);
    document.getElementById('checkoutDelivery').textContent = t.delivery ? currency(t.delivery) : 'Gratis';
    document.getElementById('checkoutTotal').textContent = currency(t.total);
}

function getCheckoutPayload(form){
    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());
    data.items = getCart();
    return data;
}

async function createCodOrder(payload){
    const res = await fetch('/api/order', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
    return res.json();
}

async function createRazorpayOrder(payload){
    const res = await fetch('/api/payment/create-razorpay-order', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({items:getCart()})});
    const data = await res.json();
    if(!data.success) throw new Error(data.message || 'Gagal membuat pesanan Razorpay.');
    return data;
}

async function handleCheckoutSubmit(e){
    e.preventDefault();
    const result = document.getElementById('orderResult');
    const payload = getCheckoutPayload(e.target);
    if(getCart().length === 0){
        result.innerHTML = 'Keranjang belanja masih kosong. Silakan tambahkan tanaman terlebih dahulu.';
        return;
    }
    result.innerHTML = 'Memproses pesanan Anda...';
    if(payload.payment_method === 'cod'){
        const data = await createCodOrder(payload);
        if(data.success){
            clearCart();
            renderCheckoutPreview();
            result.innerHTML = `<strong>Pesanan Berhasil Dibuat!</strong><p>No. Pesanan: ${data.order_no}</p><p>Total: ${currency(data.total)}</p><p>Metode Pembayaran: Bayar di Tempat (COD)</p>`;
            if(typeof speakText === 'function' && (typeof isSoundEnabled !== 'function' || isSoundEnabled())){
                speakText('Pesanan berhasil dibuat. Terima kasih telah berbelanja di Smart Plant Nursery.');
            }
        } else {
            result.innerHTML = data.message || 'Pembuatan pesanan gagal.';
        }
        return;
    }
    try{
        const rzOrder = await createRazorpayOrder(payload);
        const options = {
            key: rzOrder.key_id,
            amount: rzOrder.amount,
            currency: rzOrder.currency,
            name: 'Smart Plant Nursery',
            description: 'Pembelian Tanaman',
            order_id: rzOrder.order_id,
            prefill: {name:payload.customer_name, email:payload.email, contact:payload.phone},
            theme: {color:'#1f7a4c'},
            handler: async function(response){
                const verifyRes = await fetch('/api/payment/verify', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(response)});
                const verifyData = await verifyRes.json();
                if(verifyData.success){
                    payload.payment_method = 'razorpay';
                    payload.payment_verified = true;
                    payload.razorpay_order_id = response.razorpay_order_id;
                    payload.razorpay_payment_id = response.razorpay_payment_id;
                    const orderData = await createCodOrder(payload);
                    if(orderData.success){
                        clearCart();
                        renderCheckoutPreview();
                        result.innerHTML = `<strong>Pembayaran Online Berhasil!</strong><p>No. Pesanan: ${orderData.order_no}</p><p>ID Pembayaran: ${response.razorpay_payment_id}</p>`;
                        if(typeof speakText === 'function' && (typeof isSoundEnabled !== 'function' || isSoundEnabled())){
                            speakText('Pembayaran berhasil dan pesanan Anda telah dikonfirmasi.');
                        }
                    }
                } else {
                    result.innerHTML = verifyData.message || 'Verifikasi pembayaran gagal.';
                }
            }
        };
        const rzp = new Razorpay(options);
        rzp.open();
    }catch(err){
        result.innerHTML = err.message;
    }
}

function initCheckoutPage(){
    renderCheckoutPreview();
    const form = document.getElementById('checkoutForm');
    if(form) form.addEventListener('submit', handleCheckoutSubmit);
}
