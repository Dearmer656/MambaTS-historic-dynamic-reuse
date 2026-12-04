#!/bin/bash
#SBATCH --job-name=p347rl
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --output=pat347/rainlong/log_%j.txt
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
/project/nlp-work5/hongyu-s/state_path_attn/panda/.venv/bin/python pat347/rainlong_retr.py pat347/rainlong ${1:-val}
