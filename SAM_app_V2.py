import os, base64, tempfile, io, shutil, cv2, logging, json, time, pickle, zipfile, argparse
from logging.handlers import RotatingFileHandler
import numpy as np
import nibabel as nib
from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for, session
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime
from copy import deepcopy
from pathlib import Path
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.datastructures import FileStorage
from functools import wraps

def parse_args():
    parser = argparse.ArgumentParser(description="SAM2 Video Segmentation App")
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to run the app on')
    parser.add_argument('--port', type=int, default=8080, help='Port to run the app on')
    parser.add_argument('--debug', action='store_true', help='Run the app in debug mode')
    parser.add_argument('--credentials', type=str, required=True,
                    help='Path to credentials.json: {"username": "password", ...}')
    return parser.parse_args()

NUM_OBJECTS = 10
COLOR_ALPHA = 0.4
global_vars = None
predictor = None
inference_state = None
orig_frames = []
segmentations = []
colored_frames = []
base_path = os.path.dirname(os.path.realpath(__file__))
global_vars = {
    'username': None,
    'upload_time' : time.time(),
    'clicks': {i: [] for i in range(1, NUM_OBJECTS)},
    'points_dict': {i: {'points': [], 'labels':[], 'frame_indicies': []} for i in range(1, NUM_OBJECTS)},
    'upload_download_duration': None,
    'propagate_in_video_duration': 0,
    
    'num_obj': 10,
    'base_path': base_path,
    'local_cache_path': os.path.join(os.path.dirname(base_path), 'SAM_local_cache'),
    'example_nii_path': os.path.join(base_path, 'example_data', 'example.nii.gz'),
    'nii_filename': None,
    'nii_affine': None,
}
def reset_global_vars():
    global global_vars 
    global_vars['nii_filename'] = None
    global_vars['nii_affine'] = None
    global_vars['clicks'] = {i: [] for i in range(1, NUM_OBJECTS)}
    global_vars['points_dict'] = {i: {'points': [], 'labels':[], 'frame_indicies': []} for i in range(1, NUM_OBJECTS)}
    global_vars['upload_time'] = time.time()
    global_vars['upload_download_duration'] = None
    global_vars['propagate_in_video_duration'] = 0

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Set a secret key for session management

# Set up logger
log_file = 'app.log'
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
log_handler = RotatingFileHandler(log_file, mode='a', maxBytes=5*1024*1024, backupCount=2, encoding=None, delay=0)
log_handler.setFormatter(log_formatter)
log_handler.setLevel(logging.WARNING)
logger = logging.getLogger()
logger.setLevel(logging.ERROR)
for handler in logger.handlers[:]: logger.removeHandler(handler)
logger.addHandler(log_handler)

hashed_credentials = {}

def load_credentials(path):
    with open(path) as f:
        credentials = json.load(f)
    return {username: generate_password_hash(password) for username, password in credentials.items()}
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/login', methods=['GET', 'POST'])
def login():
    global global_vars
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in hashed_credentials and check_password_hash(hashed_credentials[username], password):
            session['username'] = username
            global_vars['username'] = username
            logger.warning(f"User {username} logged in successfully")
            return redirect(url_for('index'))
        else:
            logger.warning(f"Failed login attempt for user {username}")
            return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')

@app.route('/logout')
def logout():
    global global_vars
    global_vars['username'] = None
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return render_template('index.html')

def getColorForObjId(objId):
    colors = [
        [0, 0, 0],     # BG is black
        [0, 0, 255],     # Blue
        [255, 0, 255],   # Magenta
        [255, 255, 0],   # Yellow
        [0, 255, 255],   # Cyan
        [255, 165, 0],   # Orange
        [128, 0, 128],   # Purple
        [0, 128, 128],   # Teal
        [128, 128, 0],   # Olive
        [255, 0, 0],     # Red
        [0, 255, 0],     # Green
    ]
    return colors[objId % len(colors)]

def filter_points_dict_by_frame(cur_point_dict, target_frame):
    same_frame_list = [frame==target_frame for frame in cur_point_dict['frame_indicies']]
    return {
        'points': [x for (x, same_frame) in zip(cur_point_dict['points'], same_frame_list) if same_frame],
        'labels': [x for (x, same_frame) in zip(cur_point_dict['labels'], same_frame_list) if same_frame],
        'frame_indicies': [x for (x, same_frame) in zip(cur_point_dict['frame_indicies'], same_frame_list) if same_frame],
           }

SAM2_CANDIDATES = [
    # (checkpoint file, config name), tried in this order
    ('sam2_hiera_large.pt',   'sam2_hiera_l.yaml'),                    # original release, old repo layout
    ('sam2_hiera_large.pt',   'configs/sam2/sam2_hiera_l.yaml'),       # original checkpoint, newer repo layout
    ('sam2.1_hiera_large.pt', 'configs/sam2.1/sam2.1_hiera_l.yaml'),   # SAM 2.1
]

def init_sam2():
    global predictor
    ckpt_dir = os.path.join(base_path, 'segment-anything-2', 'checkpoints')
    errors = []
    for ckpt_name, cfg in SAM2_CANDIDATES:
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            continue
        try:
            predictor = build_sam2_video_predictor(cfg, ckpt_path)
            print(f'Loaded SAM2 checkpoint {ckpt_name} with config {cfg}')
            return
        except Exception as e:
            errors.append(f'{ckpt_name} + {cfg}: {e}')
    msg = (f'Could not load SAM2. Put sam2_hiera_large.pt or sam2.1_hiera_large.pt into {ckpt_dir}. '
           f'Errors: {errors}')
    logger.error(msg)
    raise RuntimeError(msg)

def clean_local_cache():
    if global_vars is not None:
        if not os.path.exists(global_vars['local_cache_path']): 
            Path(global_vars['local_cache_path']).mkdir(parents=True, exist_ok=True)
            return
        
        for filename in os.listdir(global_vars['local_cache_path']):
            file_path = os.path.join(global_vars['local_cache_path'], filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):   os.unlink(file_path)
                elif os.path.isdir(file_path):  shutil.rmtree(file_path)
            except Exception as e:
                logger.error(f'Failed to delete {file_path}. Reason: {e}')


def normalize_img_data(img_data, request):
    normalization = request.form.get('normalization')
    custom_min = float(request.form.get('customMin', type=str))
    custom_max = float(request.form.get('customMax', type=str))

    if normalization == 'zscore':
        non_zero_imdata = img_data[img_data>0]
        img_data = (img_data - np.mean(non_zero_imdata)) / np.std(non_zero_imdata)
        img_data = np.clip(img_data, custom_min, custom_max) #clip to 3 stds
    elif normalization == 'ct_clip':
        img_data = np.clip(img_data, -400, 600)
    elif normalization == 'custom':
        img_data = np.clip(img_data, custom_min, custom_max)
    
    min_value = np.min(img_data)
    if min_value < 0: 
        img_data += np.abs(min_value)
        min_value = 0
    return (img_data - min_value) / (np.max(img_data) - min_value) * 255

@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    global predictor, inference_state, orig_frames, colored_frames, segmentations, global_vars
    
    if 'file' not in request.files:
        logger.error("No file part in the request")
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        logger.error("No selected file")
        return jsonify({'error': 'No selected file'})
    
    if not file and file.filename.endswith('.nii.gz'):
        logger.error("Invalid file format. Needs to be nii.gz'")
        return jsonify({'error': 'Invalid file format. Needs to be nii.gz'})
    
    # try:
    reset_global_vars()
    clean_local_cache()
    
    global_vars['nii_filename'] = file.filename
    file.save(os.path.join(global_vars['local_cache_path'], file.filename))
    niiFile = nib.load(os.path.join(global_vars['local_cache_path'], file.filename))
    global_vars['nii_affine'] = niiFile.affine
    try: 
        img_data = normalize_img_data(niiFile.get_fdata(), request)
    except: 
        img_data = normalize_img_data(niiFile.get_data(), request) 
        
    logger.error(f'img_data.shape {img_data.shape}')
    if len(img_data.shape) > 3: 
        logger.error(f"Loaded image shape: {img_data.shape}")
        img_data = np.squeeze(img_data)
        logger.error(f"Removing singleton dimensions ... new shape {img_data.shape}")
        
    orig_frames = []
    for i in range(img_data.shape[-1]):
        orig_frames.append( np.stack([img_data[:, :, i]] * 3, axis=-1).astype(np.uint8) )
        img = Image.fromarray((orig_frames[-1]))
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", subsampling=0, quality=100)
        img_str = base64.b64encode(buffered.getvalue()).decode()
   
        # Save each frame as 00000.jpg, 00001.jpg, etc.
        frame_filename = os.path.join(global_vars['local_cache_path'], f"{i:05d}.jpg")
        img.save(frame_filename, format="JPEG", subsampling=0, quality=100)
        
    colored_frames = deepcopy(orig_frames)
    inference_state = predictor.init_state(video_path=global_vars['local_cache_path'])
    segmentations = np.zeros((len(orig_frames), orig_frames[-1].shape[0], orig_frames[-1].shape[1]), dtype=np.uint8)
 
    return jsonify({'success': True, 'num_frames': len(orig_frames)})
    # except Exception as e:
    #     logger.error(f"upload_file: {e}")  
    #     return jsonify({'error': str(e)})

@app.route('/upload_example', methods=['POST'])
@login_required
def upload_example():
    path = global_vars['example_nii_path']
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return jsonify({'error': 'Example file not found or empty. See "Example data" in the README.'})

    with open(path, 'rb') as f:
        file_content = f.read()

    request.files = {'file': FileStorage(
        stream=io.BytesIO(file_content),
        filename='example.nii.gz',
        content_type='application/gzip')}
    try:
        return upload_file()
    except Exception as e:
        logger.error(f"upload_example: {e}")
        return jsonify({'error': f'Could not load example file: {e}'})

@app.route('/click', methods=['POST'])
@login_required
def click():
    global global_vars
    if global_vars['nii_filename'] is None:
        return jsonify({'error': 'No file loaded to be clicked!'})

    obj_id = request.json['obj_id']
    click_data = request.json

    global_vars['clicks'][obj_id].append(click_data)
    global_vars['points_dict'][obj_id]['points'].append(np.array([click_data['x'], click_data['y']]))
    global_vars['points_dict'][obj_id]['labels'].append(int(click_data['type']=='positive'))
    global_vars['points_dict'][obj_id]['frame_indicies'].append(click_data['frame'])

    if click_data['type'] == 'positive':
        negative_click = click_data.copy()
        negative_click['type'] = 'negative'
        
        for other_obj_id in range(1, NUM_OBJECTS):
            if other_obj_id != obj_id:
                global_vars['clicks'][other_obj_id].append(negative_click)
                global_vars['points_dict'][other_obj_id]['points'].append(np.array([negative_click['x'], negative_click['y']]))
                global_vars['points_dict'][other_obj_id]['labels'].append(0)  # 0 for negative
                global_vars['points_dict'][other_obj_id]['frame_indicies'].append(negative_click['frame'])

    return jsonify({'success': True})

@app.route('/remove_click', methods=['POST'])
@login_required
def remove_click():
    global global_vars
    if global_vars['nii_filename'] is None:
        return jsonify({'error': 'No file loaded to be clicked!'})

    try:
        obj_id = request.json['obj_id']
        click_data = request.json
    
        remove_idx = [idx for (idx, click) in enumerate(global_vars['clicks'][obj_id]) if (
            click['frame'] == click_data['frame'] and
            abs(click['x'] - click_data['x']) < 3 and
            abs(click['y'] - click_data['y']) < 3
        )]
        
        remove_idx.sort(reverse=True)
        
        for index in remove_idx:
            if 0 <= index < len(global_vars['clicks'][obj_id]):
                del global_vars['clicks'][obj_id][index]
                del global_vars['points_dict'][obj_id]['points'][index]
                del global_vars['points_dict'][obj_id]['labels'][index]
                del global_vars['points_dict'][obj_id]['frame_indicies'][index]
        
        return jsonify({'success': True})
    except Exception as e:
        logger.error(f"remove_click: {e}")  
        return jsonify({'error': str(e)})

@app.route('/run_segmentation', methods=['POST'])
@login_required
def run_segmentation():
    global segmentations, inference_state, orig_frames, colored_frames
    if predictor is None:
        logger.error('run_segmentation: Predictor not initialized.')
        return jsonify({'error': 'Predictor not initialized'})
    
    try:
        frame_idx = request.json['frame']
        segmentations[frame_idx] = np.zeros(segmentations[frame_idx].shape)
        for obj_id in range(1, NUM_OBJECTS):
            if len(global_vars['points_dict'][obj_id]) > 0:
      
                frame_points_dict = filter_points_dict_by_frame(global_vars['points_dict'][obj_id], frame_idx)
                if len(frame_points_dict['points'])>0:
                    _, out_obj_ids, out_mask_logits = predictor.add_new_points(
                        inference_state=inference_state,
                        frame_idx=frame_idx,
                        obj_id=obj_id,
                        points=np.array(frame_points_dict['points']), 
                        labels=np.array(frame_points_dict['labels'])
                    )
                    mask = np.squeeze((out_mask_logits[out_obj_ids.index(obj_id)] > 0.0).cpu().numpy())
                    segmentations[frame_idx][mask] = np.uint8(obj_id)
    
            color_lookup = np.array([getColorForObjId(i) for i in range(1, NUM_OBJECTS+1)], dtype=np.uint8)
            colored_segmentation = color_lookup[segmentations[frame_idx]]
            mask = segmentations[frame_idx] > 0 
            colored_frames[frame_idx] = orig_frames[frame_idx].copy()
    
            if np.any(mask):
                colored_frames[frame_idx] = cv2.addWeighted(orig_frames[frame_idx], 1-COLOR_ALPHA, colored_segmentation, COLOR_ALPHA, 0)
                bg_mask = ~mask
                colored_frames[frame_idx][bg_mask] = orig_frames[frame_idx][bg_mask]
            else:
                colored_frames[frame_idx] = orig_frames[frame_idx]
            colored_frames[frame_idx] = colored_frames[frame_idx]
    except Exception as e:
        logger.error(f"run_segmentation: {e}")  # Debug print
        return jsonify({'error': str(e)})

    return jsonify({'success': True})

@app.route('/propagate_in_video', methods=['POST'])
@login_required
def propagate_in_video():
    global global_vars, inference_state, segmentations, orig_frames, colored_frames
    if predictor is None:
        logger.error(f"propagate_in_video: Predictor not initialized'")
        return jsonify({'error': 'Predictor not initialized'})
    
    try:
        start_time = time.time()
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
            for i, out_obj_id in enumerate(out_obj_ids):
                mask = np.squeeze(out_mask_logits[i].cpu().numpy())>0#remove channel dim
                segmentations[out_frame_idx][mask] = np.uint8(out_obj_id)
        predictor.reset_state(inference_state)
        inference_state = predictor.init_state(video_path=global_vars['local_cache_path'])
      
        color_lookup = np.array([getColorForObjId(i) for i in range(1, NUM_OBJECTS)], dtype=np.uint8)
    
        colored_frames = []
        for frame_idx, orig_frame in enumerate(orig_frames):
            segmentation = segmentations[frame_idx]
            colored_segmentation = color_lookup[segmentation]
            mask = segmentation > 0
            result = orig_frame.copy()
            if np.any(mask):
                result = cv2.addWeighted(orig_frame, 1-COLOR_ALPHA, colored_segmentation, COLOR_ALPHA, 0)
                bg_mask = ~mask
                result[bg_mask] = orig_frame[bg_mask]
            colored_frames.append(result)
        global_vars['propagate_in_video_duration'] += time.time() - start_time 

    except Exception as e:
        logger.error(f"propagate_in_video: {e}")  # Debug print
        return jsonify({'error': str(e)})
    
    return jsonify({'success': True})

@app.route('/get_frame/<int:frame_idx>/<int:obj_id>/<int:with_color>/<int:with_points>', methods=['GET'])
@login_required
def get_frame(frame_idx, obj_id, with_color, with_points):
    try:
        if 0 <= frame_idx < len(colored_frames):
          
            frame = colored_frames[frame_idx].copy() if with_color else orig_frames[frame_idx].copy()
            if with_points:
                frame_points_dict = filter_points_dict_by_frame(global_vars['points_dict'][obj_id], frame_idx)
                if len(frame_points_dict['points']) > 0:  # Add points to displayed image
                    for (x, y), label in zip(frame_points_dict['points'], frame_points_dict['labels']):
                        color = (0, 255, 0) if label == 1 else (255, 0, 0)  # Green for positive, red for negative
                        cv2.circle(frame, (int(np.round(x)), int(np.round(y))), 1, color, -1)  # Draw filled circle
            
            img_with_points = Image.fromarray(frame)
            buffered = io.BytesIO()
            img_with_points.save(buffered, format='PNG')
            frame_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            return jsonify({'frame': frame_base64})
        
        logger.error(f'get_frame: Invalid frame index') 
        return jsonify({'error': 'Invalid frame index'}) 
    
    except Exception as e:
        logger.error(f"Error get_frame: {e}")  
        return jsonify({'error': str(e)})

@app.route('/download_segmentation')  
@login_required
def download_segmentation():
    global global_vars
    if segmentations is None:
        logger.error("No segmentation available")
        return jsonify({'error': 'download_segmentation: No segmentation available'})
    
    try:
        global_vars['upload_download_duration'] = time.time() - global_vars['upload_time']
        
        nii_filename = global_vars['nii_filename'].split('.')[0]
        cached_segm_path = os.path.join(global_vars['local_cache_path'], nii_filename+'_SAM2_segm.nii.gz')
        nib.save(nib.Nifti1Image(np.transpose(segmentations, (1, 2, 0)), affine=global_vars['nii_affine']), cached_segm_path)
        
        json_dict = {x:global_vars[x] for x in global_vars if x not in ['clicks', 'points_dict', 'nii_affine']}
        json_file_path = os.path.join(global_vars['local_cache_path'], f'{nii_filename}_global_vars_noArrays.json')
        with open(json_file_path, 'w') as f:   json.dump(json_dict, f)
        pkl_file_path = os.path.join(global_vars['local_cache_path'], f'{nii_filename}_global_vars.pkl')
        with open(pkl_file_path, 'wb') as f: pickle.dump(global_vars, f)
        
        zip_path = os.path.join(global_vars['local_cache_path'], 'segmentation_package.zip')
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            zipf.write(cached_segm_path, os.path.basename(cached_segm_path))
            zipf.write(json_file_path, os.path.basename(json_file_path))
            zipf.write(pkl_file_path, os.path.basename(pkl_file_path))
    
        return send_file(zip_path, mimetype='application/zip', as_attachment=True, download_name='segmentation_package.zip')
    except Exception as e:
        logger.error(f"Error downloading segmentation: {str(e)}")
        return jsonify({'error': str(e)})
    
    
if __name__ == '__main__':
    args = parse_args()
    hashed_credentials.update(load_credentials(args.credentials))
    init_sam2()
    app.run(host=args.host, port=args.port, debug=args.debug)
