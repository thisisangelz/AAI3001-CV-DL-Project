# AAI3001-CV-DL-Project
AAI3001 Computer Vision and Deep Learning

1. 
install without gpu:
pip install torch2.5.1 torchvision0.20.1 --index-url https://download.pytorch.org/whl/cpu
install with gpu:
pip install torch2.5.1 torchvision0.20.1 --index-url https://download.pytorch.org/whl/cu118

2.
pip install -r requirements.txt

3. download the model into 'data/privi_original.pth':
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('felixbmuller/privi', 'privi_original.pth', local_dir='data')"

4. then download the datasets from the google drive weiyang shared & put inside data/ChimpACT_release (inside theres action_list.txt, labels, videos_full (163 videos, yall might get 3 diff zips when downloading from weiyang drive as long as total up to 163 shld be fine)

5. set the path:
$env:PYTHONPATH = "."               [Mac/Linux: export PYTHONPATH=.]

6. test this:
python demo_backbone.py data/ChimpACT_release/videos_full/Azibo_ObsChimp_2015_11_25_d_clip_1000_2000.mp4

whats happening now is PriVi backbone running on CPU and extracts features from any vid.
datasets from chimpact r converted to format the privi reads (vid cut into 3 sec clips, and sampled to 16 frames, resized to 224x224) then the featues r saved into the pt file
Next to do is train a classifier, on a gpu is faster
 