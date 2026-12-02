import math, time, threading, numpy as np, sounddevice as sd, keyboard, cv2, eel, os

# ─── CONFIG ───
SAMPLE_RATE, BLOCK_SIZE = 44100, 512
base_root = 261.63 
HARMONICS = [(1,1.0), (2,0.45), (3,0.75), (4,0.20), (5,0.55), (6,0.10), (7,0.35)]

# ─── STATE ───
active_notes = {}
a_lock = threading.Lock()
reservoir = 0.0
last_brightness = 0
scale_offset = 1.0 

vol_master = 0.8
rev_amt = 0.3
sens_mult = 0.65
delay_buf = np.zeros(SAMPLE_RATE); d_ptr = 0

eel.init(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web'))

@eel.expose
def update_params(v, r, s):
    global vol_master, rev_amt, sens_mult
    vol_master, rev_amt, sens_mult = float(v), float(r), float(s)
    # Debug print to confirm UI is talking to Python
    print(f"Params: Vol={vol_master}, Rev={rev_amt}, Sens={sens_mult}")

# ─── SYNTHESIS ───
def reed_wave(freq, phase, n, p):
    p_smooth = math.sin(p * math.pi / 2) 
    t = (np.arange(n) + phase) / SAMPLE_RATE
    p_curve = p_smooth ** 1.1
    wave_data = np.zeros(n)
    n_h = max(2, int(p_smooth * len(HARMONICS)))
    for i, (h, amp) in enumerate(HARMONICS[:n_h]):
        h_mult = max(0, p_smooth - (i * 0.04))
        wave_data += amp * h_mult * np.sin(2 * math.pi * freq * h * t * scale_offset)
    return np.tanh(wave_data * 1.4) * 0.4 * p_curve

def audio_cb(outdata, frames, time_info, status):
    global reservoir, d_ptr
    mixed = np.zeros(frames)
    with a_lock:
        current_p = reservoir 
        for k in list(active_notes.keys()):
            st = active_notes[k]
            wave_inst = reed_wave(st['freq'], st['phase'], frames, current_p)
            if not keyboard.is_pressed(k) or current_p < 0.001:
                decay = np.exp(-np.linspace(0, 18, frames)) 
                mixed += wave_inst * decay
                if not keyboard.is_pressed(k): del active_notes[k]
            else:
                mixed += wave_inst
                st['phase'] = (st['phase'] + frames) % SAMPLE_RATE

    mixed *= vol_master
    # Reverb
    for i in range(frames):
        echo = delay_buf[d_ptr] * rev_amt
        delay_buf[d_ptr] = mixed[i] + (echo * 0.5)
        mixed[i] += echo
        d_ptr = (d_ptr + 1) % SAMPLE_RATE
    outdata[:] = mixed.reshape(-1, 1).astype(np.float32)

def sensor_loop():
    global reservoir, last_brightness, scale_offset
    cap = cv2.VideoCapture(0)
    keys = {
        'z':base_root*0.5, 'x':base_root*0.56, 'c':base_root*0.62, 'v':base_root*0.66, 'b':base_root*0.75, 'n':base_root*0.83, 'm':base_root*0.93,
        'a':base_root, 's':base_root*1.12, 'd':base_root*1.25, 'f':base_root*1.33, 'g':base_root*1.5, 'h':base_root*1.66, 'j':base_root*1.87, 'k':base_root*2,
        'q':base_root*2.12, 'w':base_root*2.25, 'e':base_root*2.4, 'r':base_root*2.66, 't':base_root*3, 'y':base_root*3.33, 'u':base_root*3.75, 'i':base_root*4
    }
    while True:
        if keyboard.is_pressed('['): scale_offset *= 0.99
        if keyboard.is_pressed(']'): scale_offset *= 1.01
        if keyboard.is_pressed('backspace'): scale_offset = 1.0

        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            curr = np.mean(gray)
            diff = abs(curr - last_brightness)
            if diff > 0.3: reservoir += (diff / 255) * sens_mult * 8.0 # Boosted filling
            last_brightness = curr
        
        reservoir = max(0.0, min(1.0, reservoir - 0.008))
        eel.update_air(reservoir)() # Added extra () for eel callback

        for k, f in keys.items():
            if keyboard.is_pressed(k):
                with a_lock:
                    if k not in active_notes: active_notes[k] = {'freq': f, 'phase': 0}
        time.sleep(0.01)

if __name__ == "__main__":
    # Ensure Stream starts
    stream = sd.OutputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=audio_cb)
    stream.start()
    
    threading.Thread(target=sensor_loop, daemon=True).start()
    
    print("Harmonium Engine running. Opening UI...")
    try:
        eel.start('index.html', mode='user', port=8080)
    except:
        while True: time.sleep(1)