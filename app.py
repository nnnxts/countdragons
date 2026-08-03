import os
import sys
import uuid
import zipfile
import requests
import subprocess
from flask import Flask, render_template, request, send_file, jsonify, url_for, session
import yt_dlp
from pydub import AudioSegment
import librosa
import numpy as np

# Imports pour les tags ID3 et la gestion des covers dans les fichiers audio
from mutagen.id3 import ID3, TIT2, TPE1, TALB, TDRC, TCON, TRCK, APIC
from mutagen.wave import WAVE
from mutagen.mp3 import MP3

# Import pour le générateur de pochette personnalisée
from PIL import Image, ImageDraw, ImageFont

app = Flask(__name__)
app.secret_key = "nxst_audio_secret_key_cyberpunk"

UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
DOWNLOAD_FOLDER = os.path.join(os.getcwd(), 'downloads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)

USERS_DB = {}   
SHARED_ALBUMS = {} 

@app.route('/')
def home():
    return render_template('index.html')

# --- AUTHENTIFICATION ---
@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'error': 'Nom d\'utilisateur ou mot de passe manquant'}), 400
    if username in USERS_DB:
        return jsonify({'error': 'Ce nom d\'utilisateur existe déjà'}), 400

    USERS_DB[username] = {'password': password, 'albums': []}
    session['username'] = username
    return jsonify({'success': True, 'username': username})

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if username not in USERS_DB or USERS_DB[username]['password'] != password:
        return jsonify({'error': 'Identifiants invalides'}), 401

    session['username'] = username
    return jsonify({'success': True, 'username': username})

@app.route('/logout', methods=['POST'])
def logout():
    session.pop('username', None)
    return jsonify({'success': True})

@app.route('/check_auth', methods=['GET'])
def check_auth():
    username = session.get('username')
    if not username:
        return jsonify({'logged_in': False})
    
    user_albums = []
    for aid in USERS_DB[username]['albums']:
        if aid in SHARED_ALBUMS:
            user_albums.append({
                'id': aid,
                'title': SHARED_ALBUMS[aid]['title'],
                'tracks_count': len(SHARED_ALBUMS[aid]['tracks']),
                'cover': SHARED_ALBUMS[aid].get('cover', '')
            })

    return jsonify({'logged_in': True, 'username': username, 'albums': user_albums})

# --- GESTION DES ALBUMS ---
@app.route('/create_untitled_album', methods=['POST'])
def create_untitled_album():
    username = session.get('username')
    if not username:
        return jsonify({'error': 'Non connecté'}), 401

    album_title = request.form.get('title', 'Nouvel Album')
    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        return jsonify({'error': 'Aucun fichier audio fourni'}), 400

    album_id = str(uuid.uuid4())[:8]
    tracks_list = []

    for file in files:
        unique_filename = f"{str(uuid.uuid4())[:6]}_{file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(filepath)
        tracks_list.append({
            'id': str(uuid.uuid4())[:6],
            'original_name': file.filename,
            'filename': unique_filename
        })

    cover_filename = ""
    cover_file = request.files.get('cover')
    if cover_file and cover_file.filename != '':
        cover_filename = f"cover_{album_id}_{cover_file.filename}"
        cover_path = os.path.join(UPLOAD_FOLDER, cover_filename)
        cover_file.save(cover_path)

    SHARED_ALBUMS[album_id] = {
        'title': album_title,
        'owner': username,
        'cover': cover_filename,
        'tracks': tracks_list
    }

    USERS_DB[username]['albums'].append(album_id)
    album_url = url_for('view_album', album_id=album_id, _external=True)
    return jsonify({'success': True, 'url': album_url, 'album_id': album_id})

@app.route('/album/<album_id>')
def view_album(album_id):
    album = SHARED_ALBUMS.get(album_id)
    if not album:
        return "Cet album n'existe plus ou a expiré.", 404
    
    is_owner = session.get('username') == album['owner']
    return render_template('listen.html', album=album, album_id=album_id, is_owner=is_owner)

@app.route('/stream_file/<filename>')
def stream_file(filename):
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return "Fichier introuvable", 404
    return send_file(filepath)

# --- ANALYSE & DOWNLOAD DE BASE ---
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    url = data.get('url')
    if not url: return jsonify({'error': 'URL manquante'}), 400
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    COOKIE_PATH = os.path.join(BASE_DIR, 'cookies.txt')

    ydl_opts = {
        'format': 'bestaudio/best', 
        'noplaylist': True,
        'cookiefile': COOKIE_PATH
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get('title', 'Titre inconnu')
            uploader = info.get('uploader', 'Artiste inconnu')
            thumbnail_url = info.get('thumbnail', '')
            app.config['LAST_TRACK'] = {'url': url, 'title': title, 'artist': uploader, 'thumbnail': thumbnail_url}
            return jsonify({'title': title, 'artist': uploader, 'thumbnail': thumbnail_url})
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/download_mp3', methods=['GET'])
def download_mp3(): return download_audio('mp3', '320')

@app.route('/download_wav', methods=['GET'])
def download_wav(): return download_audio('wav', None)

def download_audio(codec, quality):
    track = app.config.get('LAST_TRACK')
    if not track: return "Aucune piste", 400
    postprocessors = [{'key': 'FFmpegExtractAudio', 'preferredcodec': codec}]
    if quality: postprocessors[0]['preferredquality'] = quality
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    COOKIE_PATH = os.path.join(BASE_DIR, 'cookies.txt')

    ydl_opts = {
        'format': 'bestaudio/best', 
        'outtmpl': os.path.join(DOWNLOAD_FOLDER, '%(title)s.%(ext)s'), 
        'postprocessors': postprocessors,
        'cookiefile': COOKIE_PATH
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(track['url'], download=True)
            filename = ydl.prepare_filename(info)
            audio_file = os.path.splitext(filename)[0] + f'.{codec}'
            return send_file(audio_file, as_attachment=True)
    except Exception as e: return f"Erreur : {e}", 500

@app.route('/download_cover', methods=['GET'])
def download_cover():
    track = app.config.get('LAST_TRACK')
    if not track or not track['thumbnail']: return "Aucune pochette", 400
    try:
        r = requests.get(track['thumbnail'])
        cover_path = os.path.join(DOWNLOAD_FOLDER, 'cover.jpg')
        with open(cover_path, 'wb') as f: f.write(r.content)
        return send_file(cover_path, as_attachment=True, download_name='cover.jpg')
    except Exception as e: return f"Erreur : {e}", 500

@app.route('/download_playlist', methods=['POST'])
def download_playlist():
    data = request.json
    url = data.get('url')
    if not url: return jsonify({'error': 'URL manquante'}), 400

    playlist_out = os.path.join(DOWNLOAD_FOLDER, 'playlists')
    os.makedirs(playlist_out, exist_ok=True)
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    COOKIE_PATH = os.path.join(BASE_DIR, 'cookies.txt')

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(playlist_out, '%(playlist_title)s/%(title)s.%(ext)s'),
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3', 'preferredquality': '320'}],
        'ignoreerrors': True,
        'cookiefile': COOKIE_PATH,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            playlist_title = info.get('title') or info.get('playlist_title') or 'Album_Playlist'
        return jsonify({'success': True, 'message': f"Playlist '{playlist_title}' téléchargée dans downloads/playlists !"})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/cut_audio', methods=['POST'])
def cut_audio():
    if 'file' not in request.files: return jsonify({'error': 'Fichier manquant'}), 400
    file = request.files['file']
    start_sec = float(request.form.get('start', 0))
    end_sec = float(request.form.get('end', 10))
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    ext = file.filename.split('.')[-1].lower()
    audio = AudioSegment.from_file(filepath, format=ext)
    cut_segment = audio[start_sec * 1000:end_sec * 1000]
    output_path = os.path.join(DOWNLOAD_FOLDER, f"cut_{file.filename}")
    cut_segment.export(output_path, format=ext)
    return send_file(output_path, as_attachment=True)

@app.route('/analyze_track', methods=['POST'])
def analyze_track():
    if 'file' not in request.files: return jsonify({'error': 'Fichier manquant'}), 400
    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    try:
        y, sr = librosa.load(filepath, sr=22050)
        duration_sec = librosa.get_duration(y=y, sr=sr)
        minutes, seconds = int(duration_sec // 60), int(duration_sec % 60)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
        while bpm > 140: bpm /= 2
        while bpm < 70 and bpm > 0: bpm *= 2
        harmonic = librosa.effects.harmonic(y)
        chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        best_score, best_key, is_minor = -1, "C", False
        for i in range(12):
            maj_corr = np.corrcoef(np.roll(chroma_mean, -i), major_profile)[0, 1]
            min_corr = np.corrcoef(np.roll(chroma_mean, -i), minor_profile)[0, 1]
            if maj_corr > best_score: best_score, best_key, is_minor = maj_corr, notes[i], False
            if min_corr > best_score: best_score, best_key, is_minor = min_corr, notes[i], True
        key_str = f"{best_key} Minor" if is_minor else f"{best_key} Major"
        root_idx = notes.index(best_key)
        rel_idx = (root_idx + 3) % 12 if is_minor else (root_idx - 3) % 12
        relative_key = f"{notes[rel_idx]} Major" if is_minor else f"{notes[rel_idx]} Minor"
        alt_key = relative_key 
        return jsonify({
            'success': True, 
            'filename': file.filename, 
            'bpm': round(bpm, 1), 
            'key': key_str, 
            'alt_key': alt_key, 
            'relative_key': relative_key, 
            'duration': f"{minutes}:{seconds:02d}"
        })
    except Exception as e: return jsonify({'error': str(e)}), 500

# --- SMART ID3 TAG EDITOR ---
@app.route('/edit_tags', methods=['POST'])
def edit_tags():
    if 'audio' not in request.files:
        return jsonify({'error': 'Fichier audio manquant'}), 400

    audio_file = request.files['audio']
    title = request.form.get('title', '').strip()
    artist = request.form.get('artist', '').strip()
    album = request.form.get('album', '').strip()
    year = request.form.get('year', '').strip()
    genre = request.form.get('genre', '').strip()
    track_num = request.form.get('track_num', '').strip()

    ext = audio_file.filename.split('.')[-1].lower()
    filepath = os.path.join(UPLOAD_FOLDER, f"tag_{str(uuid.uuid4())[:6]}_{audio_file.filename}")
    audio_file.save(filepath)

    cover_file = request.files.get('cover')
    cover_data = None
    mime_type = 'image/jpeg'
    if cover_file and cover_file.filename != '':
        cover_data = cover_file.read()
        if cover_file.filename.lower().endswith('.png'):
            mime_type = 'image/png'

    try:
        if ext == 'mp3':
            try:
                audio = ID3(filepath)
            except Exception:
                audio = ID3()
            
            if title: audio.add(TIT2(encoding=3, text=title))
            if artist: audio.add(TPE1(encoding=3, text=artist))
            if album: audio.add(TALB(encoding=3, text=album))
            if year: audio.add(TDRC(encoding=3, text=year))
            if genre: audio.add(TCON(encoding=3, text=genre))
            if track_num: audio.add(TRCK(encoding=3, text=track_num))
            
            if cover_data:
                audio.add(APIC(encoding=3, mime=mime_type, type=3, desc='Cover', data=cover_data))
            
            audio.save(filepath, v2_version=3)

        out_filename = f"tagged_{audio_file.filename}"
        out_path = os.path.join(DOWNLOAD_FOLDER, out_filename)
        os.replace(filepath, out_path)

        return send_file(out_path, as_attachment=True)
    except Exception as e:
        return jsonify({'error': f"Erreur lors de l'édition des tags : {str(e)}"}), 500

# --- GÉNÉRATEUR DE VIDÉO WAVEFORM ---
@app.route('/generate_visualizer', methods=['POST'])
def generate_visualizer():
    if 'audio' not in request.files or 'cover' not in request.files:
        return jsonify({'error': 'Audio ou pochette manquante'}), 400

    audio_file = request.files['audio']
    cover_file = request.files['cover']

    audio_path = os.path.join(UPLOAD_FOLDER, audio_file.filename)
    cover_path = os.path.join(UPLOAD_FOLDER, cover_file.filename)
    audio_file.save(audio_path)
    cover_file.save(cover_path)

    output_video = os.path.join(DOWNLOAD_FOLDER, f"visualizer_{os.path.splitext(audio_file.filename)[0]}.mp4")

    try:
        cmd = [
            'ffmpeg', '-y',
            '-loop', '1', '-i', cover_path,
            '-i', audio_path,
            '-filter_complex', '[1:a]aformat=channel_layouts=mono,showwaves=s=1280x240:colors=#00ffff|#ff00ff:mode=line[waveform];[0:v]scale=1280:720[bg];[bg][waveform]overlay=0:480[v]',
            '-map', '[v]', '-map', '1:a',
            '-c:v', 'libx264', '-tune', 'stillimage', '-c:a', 'aac', '-b:a', '192k',
            '-shortest', output_video
        ]
        subprocess.run(cmd, check=True)
        return send_file(output_video, as_attachment=True)
    except Exception as e:
        return jsonify({'error': f"Erreur FFmpeg : {str(e)}"}), 500

# --- MINI PIXLR / GÉNÉRATEUR DE COVERS PERSONNALISÉES ---
@app.route('/api/generate_cover', methods=['POST'])
def api_generate_cover():
    data = request.json or {}
    title = data.get('title', 'Titre').strip()
    artist = data.get('artist', 'Artiste').strip()
    bg_color = data.get('bgColor', '#14141e')
    text_color = data.get('textColor', '#00ffff')

    img_size = 1000
    try:
        bg_rgb = tuple(int(bg_color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
    except Exception:
        bg_rgb = (20, 20, 30)

    image = Image.new('RGB', (img_size, img_size), color=bg_rgb)
    draw = ImageDraw.Draw(image)

    try:
        font_title = ImageFont.truetype("arial.ttf", size=70)
        font_artist = ImageFont.truetype("arial.ttf", size=45)
    except IOError:
        font_title = ImageFont.load_default()
        font_artist = ImageFont.load_default()

    title_bbox = draw.textbbox((0, 0), title, font=font_title)
    title_w = title_bbox[2] - title_bbox[0]
    
    artist_bbox = draw.textbbox((0, 0), artist, font=font_artist)
    artist_w = artist_bbox[2] - artist_bbox[0]

    x_title = (img_size - title_w) / 2
    y_title = (img_size / 2) - 60
    x_artist = (img_size - artist_w) / 2
    y_artist = (img_size / 2) + 20

    draw.text((x_title, y_title), title, fill=text_color, font=font_title)
    draw.text((x_artist, y_artist), artist, fill="#ff00ff", font=font_artist)

    output_path = os.path.join(DOWNLOAD_FOLDER, f"pixlr_cover_{str(uuid.uuid4())[:6]}.jpg")
    image.save(output_path, quality=95)
    return send_file(output_path, as_attachment=True)

# --- GIF MAKER ---
@app.route('/api/generate_gif', methods=['POST'])
def api_generate_gif():
    if 'video' not in request.files:
        return jsonify({'error': 'Fichier vidéo manquant pour le GIF'}), 400

    video_file = request.files['video']
    video_path = os.path.join(UPLOAD_FOLDER, video_file.filename)
    video_file.save(video_path)

    gif_filename = f"animation_{str(uuid.uuid4())[:6]}.gif"
    gif_path = os.path.join(DOWNLOAD_FOLDER, gif_filename)

    try:
        cmd = [
            'ffmpeg', '-y',
            '-ss', '0', '-t', '5',
            '-i', video_path,
            '-vf', 'fps=15,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse',
            gif_path
        ]
        subprocess.run(cmd, check=True)
        return send_file(gif_path, as_attachment=True)
    except Exception as e:
        return jsonify({'error': f"Erreur GIF Maker : {str(e)}"}), 500

# --- EXPORT KIT EP / PRESS KIT ---
@app.route('/export_press_kit/<album_id>', methods=['GET'])
def export_press_kit(album_id):
    album = SHARED_ALBUMS.get(album_id)
    if not album:
        return "Album introuvable", 404

    zip_filename = f"PressKit_{album['title'].replace(' ', '_')}.zip"
    zip_path = os.path.join(DOWNLOAD_FOLDER, zip_filename)

    with zipfile.ZipFile(zip_path, 'w') as zipf:
        if album.get('cover'):
            cover_full_path = os.path.join(UPLOAD_FOLDER, album['cover'])
            if os.path.exists(cover_full_path):
                zipf.write(cover_full_path, arcname=album['cover'])

        for track in album['tracks']:
            track_full_path = os.path.join(UPLOAD_FOLDER, track['filename'])
            if os.path.exists(track_full_path):
                zipf.write(track_full_path, arcname=track['original_name'])

        info_txt_path = os.path.join(UPLOAD_FOLDER, 'info.txt')
        with open(info_txt_path, 'w', encoding='utf-8') as f:
            f.write(f"=== PRESS KIT / EP KIT ===\n")
            f.write(f"Titre de l'album : {album['title']}\n")
            f.write(f"Propriétaire / Artiste : {album['owner']}\n\n")
            f.write(f"Pistes incluses :\n")
            for track in album['tracks']:
                f.write(f"- {track['original_name']}\n")
        
        zipf.write(info_txt_path, arcname='Credits_et_Infos.txt')

    return send_file(zip_path, as_attachment=True)

# --- AI STEM SPLITTER ---
@app.route('/split_audio', methods=['POST'])
def split_audio():
    audio_path = None
    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        audio_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(audio_path)
    else:
        track = app.config.get('LAST_TRACK')
        if not track: return jsonify({'error': 'Aucun fichier ni lien'}), 400
        
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        COOKIE_PATH = os.path.join(BASE_DIR, 'cookies.txt')
        
        ydl_opts = {
            'format': 'bestaudio/best', 
            'outtmpl': os.path.join(DOWNLOAD_FOLDER, 'temp_youtube_split.%(ext)s'), 
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3'}],
            'cookiefile': COOKIE_PATH
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(track['url'], download=True)
            audio_path = os.path.join(DOWNLOAD_FOLDER, 'temp_youtube_split.mp3')

    separated_out = os.path.join(DOWNLOAD_FOLDER, 'separated')
    os.makedirs(separated_out, exist_ok=True)
    try:
        cmd = [
            sys.executable, '-m', 'demucs', 
            '-n', 'htdemucs', 
            '-d', 'cpu', 
            '--two-stems', 'vocals', 
            '-o', separated_out, 
            audio_path
        ]
        subprocess.run(cmd, check=True, timeout=300)
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        stems = {
            'vocals': url_for('stream_separated', base_name=base_name, stem_name='vocals.wav', _external=True),
            'instrumental': url_for('stream_separated', base_name=base_name, stem_name='no_vocals.wav', _external=True)
        }
        return jsonify({'success': True, 'stems': stems})
    except subprocess.TimeoutExpired:
        return jsonify({'error': 'Le traitement a pris trop de temps et a expiré (Timeout).'}), 504
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stream_separated/<base_name>/<stem_name>')
def stream_separated(base_name, stem_name):
    filepath = os.path.join(DOWNLOAD_FOLDER, 'separated', 'htdemucs', base_name, stem_name)
    if not os.path.exists(filepath): return "Introuvable", 404
    return send_file(filepath, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
