if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/weather" ]; then
    mkdir ./logs/weather
fi

if [ ! -d "./logs/weather/TQ" ]; then
    mkdir ./logs/weather/TQ
fi

if [ ! -d "./logs/weather/TQ/96" ]; then
    mkdir ./logs/weather/TQ/96
fi

if [ ! -d "./logs/weather/TQ/192" ]; then
    mkdir ./logs/weather/TQ/192
fi

if [ ! -d "./logs/weather/TQ/336" ]; then
    mkdir ./logs/weather/TQ/336
fi

if [ ! -d "./logs/weather/TQ/720" ]; then
    mkdir ./logs/weather/TQ/720
fi

export CUDA_VISIBLE_DEVICES=0

model_name=CycleTwo
des='CycleTwo-Weather'
seq_len=96
random_seed=42
batch_size=64

python -u run_CycleTwo.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --model_id weather_96_96 \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 96 \
    --enc_in 21 \
    --dec_in 21 \
    --cycle 144 \
    --patch_len 4 \
    --d_model 4096 \
    --d_ff 4096 \
    --alpha 1 \
    --beta 0.5 \
    --des $des \
    --train_epochs 30 \
    --patience 5 \
    --batch_size 256 \
    --learning_rate 0.01 \
    --itr 1 \
    --random_seed 2021 \
    2>&1 | tee logs/weather/TQ/96/TQ_${model_name}_weather_${seq_len}_96_batch_size256_lr0.01_d_model4096_d_ff4096_seed2021.log

python -u run_CycleTwo.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --model_id weather_96_192 \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 21 \
    --dec_in 21 \
    --cycle 144 \
    --patch_len 4 \
    --d_model 128 \
    --d_ff 2048 \
    --alpha 1 \
    --beta 0.5 \
    --des $des \
    --train_epochs 30 \
    --patience 5 \
    --batch_size 128 \
    --learning_rate 0.001 \
    --itr 1 \
    --random_seed 42\
    --lradj type3 \
    2>&1 | tee logs/weather/TQ/192/TQ_${model_name}_weather_${seq_len}_192_batch_size128_lr0.001_d_model128_d_ff2048_seed42.log


python -u run_CycleTwo.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --model_id weather_96_336 \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 336 \
    --enc_in 21 \
    --dec_in 21 \
    --cycle 144 \
    --patch_len 4 \
    --d_model 512 \
    --d_ff 2048 \
    --alpha 1 \
    --beta 0.5 \
    --des $des \
    --train_epochs 30 \
    --patience 5 \
    --batch_size 256 \
    --learning_rate 0.005 \
    --itr 1 \
    --random_seed 2025 \
    2>&1 | tee logs/weather/TQ/336/TQ_${model_name}_weather_${seq_len}_336_batch_size256_lr0.005_d_model512_d_ff2048_seed2025.log

for random_seed in 2024 
do
  python -u run_CycleTwo.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --model_id weather_96_96 \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 720 \
    --enc_in 21 \
    --dec_in 21 \
    --cycle 144 \
    --patch_len 16 \
    --d_model 512 \
    --d_ff 2048 \
    --alpha 1 \
    --beta 0.7 \
    --des $des \
    --train_epochs 30 \
    --patience 5 \
    --batch_size 512 \
    --learning_rate 0.005 \
    --itr 1 \
    --random_seed $random_seed \
    2>&1 | tee logs/weather/TQ/720/TQ_${model_name}_weather_${seq_len}_720_batch_size512_lr0.005_d_model512_d_ff2048_seed${random_seed}.log
done

