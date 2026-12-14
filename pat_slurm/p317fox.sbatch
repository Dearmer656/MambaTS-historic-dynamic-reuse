#!/bin/bash
# PAT-317 FoX arm: Timer-XL TimeAttention pos = fox (NoPE + FoX forget gate), official recipe, same protocol as p317.sbatch.
# usage: sbatch pat_slurm/p317fox.sbatch D CFG "SEEDS" [EPOCHS]   D = E1 | E2 | W, CFG = a (N=7) | b (N=28); all seeds in parallel on one GPU
#SBATCH --job-name=p317fox
#SBATCH --output=pat_logs/p317/slurm_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat317fox
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
D=$1; CFG=$2; SEEDS=$3; EP=${4:-10}
case $D in
  E1) A="--root_path ./dataset/ETT-small/ --data_path ETTh1.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; ST=1 ;;
  E2) A="--root_path ./dataset/ETT-small/ --data_path ETTh2.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; ST=1 ;;
  W) A="--root_path ./dataset/weather/ --data_path weather.csv --e_layers 4 --d_model 512 --d_ff 2048 --batch_size 32 --learning_rate 0.0005 --lradj type1"; ST=6 ;;
esac
case $CFG in
  a) T="--seq_len 672 --input_token_len 96 --output_token_len 96 --test_seq_len 672" ;;
  b) T="--seq_len 672 --input_token_len 24 --output_token_len 96 --test_seq_len 672" ;;
esac
P=fox
for s in $SEEDS; do
  (
  ID=p317_${D}_${CFG}_${P}_s${s}_ep${EP}
  C="--task_name forecast --model timer_xl --data MultivariateDatasetBenchmark --model_id $ID --train_epochs $EP --gpu 0 --use_norm --valid_last --num_workers 2 --seed $s --pos $P $T $A"
  LOG=pat_logs/p317/${ID}.txt
  echo "commit $(git rev-parse --short HEAD) $D $CFG $P seed $s ep $EP host $(hostname)" > $LOG
  python -u run.py --is_training 1 --test_pred_len 96 $C >> $LOG 2>&1
  DIR=$(grep -a ">>>>>>>start training" $LOG | tail -1 | sed -E 's/.*training : //; s/>+$//')
  for H in 96 192 336 720; do
    echo "== H $H" >> $LOG
    if [ $H -eq 96 ]; then export PAT317_FOXDUMP=pat_logs/p317fox_gates/${ID}.npz PAT317_FOXDUMP_STRIDE=$ST; else unset PAT317_FOXDUMP; fi
    python -u run.py --is_training 0 --test_pred_len $H --test_dir $DIR $C >> $LOG 2>&1
  done
  ) &
done
wait
