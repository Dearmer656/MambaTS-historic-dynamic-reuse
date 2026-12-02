#!/bin/bash
# PAT-347: single-task Timer-XL, retrieval + residual vs direct, pos in rope|nope|path|lie. Origins t >= 2048 for all arms.
# usage: sbatch [--gres=...] pat_slurm/p347.sbatch D "ARM ARM ..."   D = E1 | M1 | E2 | M2 | W | ECL | TRA ; ARM = {dir,res}_{rope,nope,path,lie}
# P347_TEST_H="96 336": test-only re-run of an already trained arm (checkpoint dir from its log).
# Arms listed run in parallel on the allocated GPU. Recipes: E1 official ETTh1 script; M1 / E2 / M2 = ETTh1 recipe (no official script);
# W = paper Table 11 (as PAT-317); ECL official script; TRA paper (4 layers, lr 1e-3, bs 4; other args as ECL). ECL/TRA: --grad_ckpt (exact, memory only).
#SBATCH --job-name=p347
#SBATCH --output=pat_logs/p347/slurm_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4-04:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
D=$1; ARMS=$2
case $D in
  E1) A="--root_path ./dataset/ETT-small/ --data_path ETTh1.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; N=ETTh1 ;;
  M1) A="--root_path ./dataset/ETT-small/ --data_path ETTm1.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; N=ETTm1 ;;
  E2) A="--root_path ./dataset/ETT-small/ --data_path ETTh2.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; N=ETTh2 ;;
  M2) A="--root_path ./dataset/ETT-small/ --data_path ETTm2.csv --e_layers 1 --d_model 1024 --d_ff 2048 --batch_size 32 --learning_rate 0.0001 --lradj type1"; N=ETTm2 ;;
  W) A="--root_path ./dataset/weather/ --data_path weather.csv --e_layers 4 --d_model 512 --d_ff 2048 --batch_size 32 --learning_rate 0.0005 --lradj type1"; N=weather ;;
  ECL) A="--root_path ./dataset/electricity/ --data_path electricity.csv --e_layers 5 --d_model 512 --d_ff 2048 --batch_size 4 --learning_rate 0.0005 --cosine --tmax 10 --grad_ckpt"; N=electricity ;;
  TRA) A="--root_path ./dataset/traffic/ --data_path traffic.csv --e_layers 4 --d_model 512 --d_ff 2048 --batch_size 4 --learning_rate 0.001 --cosine --tmax 10 --grad_ckpt"; N=traffic ;;
esac
T="--task_name forecast --model timer_xl --seq_len 672 --input_token_len 96 --output_token_len 96 --test_seq_len 672 --train_epochs 10 --gpu 0 --use_norm --valid_last --num_workers 1 --seed 2021 --err_dir pat347/err $P347_EXTRA"
for ARM in $ARMS; do
  (
  MODE=${ARM%%_*}; P=${ARM#*_}; ID=p347_${D}_${ARM}
  LOG=pat_logs/p347/${ID}.txt
  if [ -n "$P347_TEST_H" ]; then                                   # re-test a trained run only (no training): per-channel errors
    DIR=$(grep -a ">>>>>>>start training" $LOG | tail -1 | sed -E 's/.*training : //; s/>+$//')
    L2=pat_logs/p347/${ID}_retest.txt
    echo "commit $(git rev-parse --short HEAD) retest $DIR H $P347_TEST_H host $(hostname) job $SLURM_JOB_ID" > $L2
    for H in $P347_TEST_H; do echo "== H $H" >> $L2; python -u run.py --is_training 0 --test_pred_len $H --test_dir $DIR --model_id $ID --data RetrDirect --pos $P $T $A >> $L2 2>&1; done
    echo DONE >> $L2; exit 0
  fi
  echo "commit $(git rev-parse --short HEAD) $D $ARM seed 2021 host $(hostname) job $SLURM_JOB_ID" > $LOG
  if [ $MODE = res ]; then
    python -u run.py --is_training 1 --model_id $ID --data RetrResidual --residual --retr_params pat347/out/${N}_retr_params.npz --pos $P $T $A >> $LOG 2>&1
  else
    C="--model_id $ID --data RetrDirect --pos $P $T $A"
    python -u run.py --is_training 1 --test_pred_len 96 $C >> $LOG 2>&1
    DIR=$(grep -a ">>>>>>>start training" $LOG | tail -1 | sed -E 's/.*training : //; s/>+$//')
    for H in 192 336 720; do echo "== H $H" >> $LOG; python -u run.py --is_training 0 --test_pred_len $H --test_dir $DIR $C >> $LOG 2>&1; done
  fi
  echo DONE >> $LOG
  ) &
done
wait
