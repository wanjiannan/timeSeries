if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Solar" ]; then
    mkdir ./logs/Solar
fi

if [ ! -d "./logs/Solar/CycleMultiGate" ]; then
    mkdir ./logs/Solar/CycleMultiGate
fi

if [ ! -d "./logs/Solar/CycleMultiGate/96" ]; then
    mkdir ./logs/Solar/CycleMultiGate/96
fi

if [ ! -d "./logs/Solar/CycleMultiGate/192" ]; then
    mkdir ./logs/Solar/CycleMultiGate/192
fi

if [ ! -d "./logs/Solar/CycleMultiGate/336" ]; then
    mkdir ./logs/Solar/CycleMultiGate/336
fi

if [ ! -d "./logs/Solar/CycleMultiGate/720" ]; then
    mkdir ./logs/Solar/CycleMultiGate/720
fi

export CUDA_VISIBLE_DEVICES=0

model_name=CycleMultiGate
model_type=mlp

root_path_name=./dataset/Solar
data_path_name=solar_AL.txt
model_id_name=Solar
data_name=Solar

seq_len=96

for pred_len in  96
do
for random_seed in 42 2021 2022 2025 2026
do
for lr in 0.01 0.005 0.0001 0.0008 0.0005 0.00001
do
for batch_size in 4 8 16 32 64 128 256 512
do
for d_model in 1024
do
for d_ff in 2048
do

    log_file=logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

    if [ -f "$log_file" ]; then
        echo "[Skip] Already done: $log_file"
        continue
    fi

    python -u run_CycleTwo.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --d_model $d_model \
      --d_ff $d_ff \
      --alpha 1 \
      --beta 0.5 \
      --patch_len 4 \
      --enc_in 137 \
      --dec_in 137 \
      --cycle 144 \
      --multi_cycles 24 144 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done

for pred_len in  192
do
for random_seed in 42 2021 2022 2025 2026
do
for lr in 0.01 0.005 0.0001 0.0008 0.0005 0.00001
do
for batch_size in 4 8 16 32 64 128 256 512
do
for d_model in 1024
do
for d_ff in 2048
do

    log_file=logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

    if [ -f "$log_file" ]; then
        echo "[Skip] Already done: $log_file"
        continue
    fi

    python -u run_CycleTwo.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --d_model $d_model \
      --d_ff $d_ff \
      --alpha 1 \
      --beta 0.5 \
      --patch_len 4 \
      --enc_in 137 \
      --dec_in 137 \
      --cycle 144 \
      --multi_cycles 24 144 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done

for pred_len in  336
do
for random_seed in 42 2021 2022 2025 2026
do
for lr in 0.01 0.005 0.0001 0.0008 0.0005 0.00001
do
for batch_size in 4 8 16 32 64 128 256 512
do
for d_model in 1024
do
for d_ff in 4096
do

    log_file=logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

    if [ -f "$log_file" ]; then
        echo "[Skip] Already done: $log_file"
        continue
    fi

    python -u run_CycleTwo.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --d_model $d_model \
      --d_ff $d_ff \
      --alpha 1 \
      --beta 0.5 \
      --patch_len 4 \
      --enc_in 137 \
      --dec_in 137 \
      --cycle 144 \
      --multi_cycles 24 144 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done

for pred_len in  720
do
for random_seed in 42 2021 2022 2025 2026
do
for lr in 0.01 0.005 0.0001 0.0008 0.0005 0.00001
do
for batch_size in 4 8 16 32 64 128 256 512
do
for d_model in 1024
do
for d_ff in 4096
do

    log_file=logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

    if [ -f "$log_file" ]; then
        echo "[Skip] Already done: $log_file"
        continue
    fi

    python -u run_CycleTwo.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --d_model $d_model \
      --d_ff $d_ff \
      --alpha 1 \
      --beta 0.5 \
      --patch_len 4 \
      --enc_in 137 \
      --dec_in 137 \
      --cycle 144 \
      --multi_cycles 24 144 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/Solar/CycleMultiGate/${pred_len}/${model_name}Solar_${seq_len}_${pred_len}_patch_len4_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done
