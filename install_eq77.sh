#!/bin/bash

#worked on 81, Ubuntu 24.04

set -e  # Exit immediately on error
set -o pipefail


#run command: bash install_eq77.sh


echo "========================= Updating APT packages =========================" 
sudo apt-get update

echo "Installing libosmesa6-dev..."
sudo apt-get install -y libosmesa6-dev || echo "⚠️ Warning: libosmesa6-dev failed to install"

echo "Installing libgl1-mesa-glx..."
sudo apt-get install -y libgl1-mesa-glx || echo "⚠️ Warning: libgl1-mesa-glx failed to install"

echo "Installing libglfw3..."
sudo apt-get install -y libglfw3 || echo "⚠️ Warning: libglfw3 failed to install"

echo "Installing patchelf..."
sudo apt-get install -y patchelf || echo "⚠️ Warning: patchelf failed to install"

echo "Installing gfortran..."
sudo apt-get install -y gfortran || echo "⚠️ Warning: gfortran failed to install"

echo "Installing libegl1-mesa-dev..."
sudo apt-get install -y libegl1-mesa-dev || echo "⚠️ Warning: libegl1-mesa-dev failed to install"


# ========== CONFIG ==========
ROBOSUITE_ZOO_REPO="https://github.com/ARISE-Initiative/robosuite-task-zoo.git"
# EQDIFF_REPO="https://github.com/pointW/equidiff.git"
# EQDIFF_REPO="https://github.com/nsojib/equidiff.git"  # Uncomment to use fork
INSTALL_DIR="$HOME/equidiff"
CONDA_ENV_NAME="equidiff"
# ============================


echo "========================= Cloning EquiDiff ========================="
# git clone "$EQDIFF_REPO" "$INSTALL_DIR"
git clone -b 77 https://github.com/nsojib/equidiff.git "$INSTALL_DIR"

cd "$INSTALL_DIR"



# -------- Conda init (works even if conda isn't on PATH) --------
if command -v conda >/dev/null 2>&1; then
  # Fast path
  eval "$(conda shell.bash hook)"
else
  # Try common install locations
  for CAND in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
    if [ -f "$CAND/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1090
      source "$CAND/etc/profile.d/conda.sh"
      break
    fi
  done
  # If still not initialized, bail out
  command -v conda >/dev/null 2>&1 || { echo "conda not found; install or add to PATH"; exit 1; }
fi




echo "========================= Creating Conda Environment ========================="
conda env create -f conda_environment.yaml --solver=libmamba -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

# --- Set up envs directory ---
mkdir -p envs 


echo "========================= Installing MimicGen ========================="
cd "$INSTALL_DIR/envs"
git clone https://github.com/NVlabs/mimicgen_environments.git
cd mimicgen_environments
git checkout 081f7dbbe5fff17b28c67ce8ec87c371f32526a9
pip install -e .


echo "========================= Cloning Robosuite Task Zoo ========================="
cd "$INSTALL_DIR/envs"
git clone "$ROBOSUITE_ZOO_REPO" robosuite-task-zoo
cd robosuite-task-zoo
git checkout 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed

echo "🛠️  Patching setup.py (removing install_requires)"
sed -i '/install_requires=\[/,/],/d' setup.py

pip install -e .


#uninstall old torch
pip uninstall -y torch torchvision torchaudio


#cuda 12.8
# pip3 install torch torchvision

#cuda 12.9
# pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu129


echo "========================= Installing huggingface_hub fix ========================="
pip install huggingface_hub==0.25.2


echo "========================= ✅ Installation Complete ========================="


cd "$HOME"
# download abs data files.
wget https://universitysystemnh-my.sharepoint.com/:u:/g/personal/mb1215_usnh_edu/EVSq-3nYqbREtSI4cw68t0gBd33dDP3dOIRqAeYRij0ZQw?download=1 -O gib_coffee_abs_s4_70_mi.hdf
wget https://universitysystemnh-my.sharepoint.com/:u:/g/personal/mb1215_usnh_edu/EZE6eA2DLhFOrINe-WLZfWMBTh3EEg6F-o41dTsGzC7Czg?download=1 -O gib_mug_abs_s4_60_mi.hdf5
# wget https://universitysystemnh-my.sharepoint.com/:u:/g/personal/mb1215_usnh_edu/EWGD801O--BHtxdsxpYoyyIBZPElm3TG8l1mqjs_WMFodw?download=1 -O gib_square_abs_s4_mi.hdf5
# wget https://universitysystemnh-my.sharepoint.com/:u:/g/personal/mb1215_usnh_edu/EdPcjl7pISZItK7YOpk9ggwBLpfomw1eWtFKwKJAjAW3pg?download=1 -O gib_kitchen_abs_s4_50_mi.hdf5

