if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/electricity" ]; then
    mkdir ./logs/electricity
fi

if [ ! -d "./logs/electricity/CycleMultiGateAblation2" ]; then
    mkdir ./logs/electricity/CycleMultiGateAblation2
fi

if [ ! -d "./logs/electricity/CycleMultiGateAblation2/96" ]; then
    mkdir ./logs/electricity/CycleMultiGateAblation2/96
fi

if [ ! -d "./logs/electricity/CycleMultiGateAblation2/192" ]; then
    mkdir ./logs/electricity/CycleMultiGateAblation2/192
fi

if [ ! -d "./logs/electricity/CycleMultiGateAblation2/336" ]; then
    mkdir ./logs/electricity/CycleMultiGateAblation2/336
fi

if [ ! -d "./logs/electricity/CycleMultiGateAblation2/720" ]; then
    mkdir ./logs/electricity/CycleMultiGateAblation2/720
fi

export CUDA_VISIBLE_DEVICES=0

model_name=CycleMultiGateAblation2
model_type=mlp

root_path_name=./dataset/electricity
data_path_name=electricity.csv
model_id_name=electricity
data_name=custom

seq_len=96

# for pred_len in  96
# do
# for random_seed in 42
# do
# for lr in  0.0005
# do
# for batch_size in 4
# do
# for d_model in 4096
# do
# for d_ff in 4096
# do

#     log_file=logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

#     if [ -f "$log_file" ]; then
#         echo "[Skip] Already done: $log_file"
#         continue
#     fi

#     python -u run_CycleTwo.py \
#       --task_name long_term_forecast \
#       --is_training 1 \
#       --root_path $root_path_name \
#       --data_path $data_path_name \
#       --model_id $model_id_name'_'$seq_len'_'$pred_len \
#       --model $model_name \
#       --data $data_name \
#       --features M \
#       --seq_len $seq_len \
#       --pred_len $pred_len \
#       --d_model $d_model \
#       --d_ff $d_ff \
#       --alpha 1 \
#       --beta 0.5 \
#       --patch_len 16 \
#       --enc_in 321 \
#       --dec_in 321 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done

# for pred_len in  192
# do
# for random_seed in 42
# do
# for lr in 0.0001
# do
# for batch_size in  4
# do
# for d_model in 8192
# do
# for d_ff in 8192
# do

#     log_file=logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

#     if [ -f "$log_file" ]; then
#         echo "[Skip] Already done: $log_file"
#         continue
#     fi

#     python -u run_CycleTwo.py \
#       --task_name long_term_forecast \
#       --is_training 1 \
#       --root_path $root_path_name \
#       --data_path $data_path_name \
#       --model_id $model_id_name'_'$seq_len'_'$pred_len \
#       --model $model_name \
#       --data $data_name \
#       --features M \
#       --seq_len $seq_len \
#       --pred_len $pred_len \
#       --d_model $d_model \
#       --d_ff $d_ff \
#       --alpha 1 \
#       --beta 0.5 \
#       --patch_len 16 \
#       --enc_in 321 \
#       --dec_in 321 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done

for pred_len in  336
do
for random_seed in 42
do
for lr in 0.0001 
do
for batch_size in  4 
do
for d_model in 8192
do
for d_ff in 8192
do

    log_file=logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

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
      --patch_len 16 \
      --enc_in 321 \
      --dec_in 321 \
      --cycle 168 \
      --multi_cycles 24 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done

# for pred_len in  720
# do
# for random_seed in 42
# do
# for lr in 0.005 0.0005 0.0001 0.00008 
# do
# for batch_size in  4 8 16 32 64 128 256 
# do
# for d_model in 4096
# do
# for d_ff in 8192
# do

#     log_file=logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

#     if [ -f "$log_file" ]; then
#         echo "[Skip] Already done: $log_file"
#         continue
#     fi

#     python -u run_CycleTwo.py \
#       --task_name long_term_forecast \
#       --is_training 1 \
#       --root_path $root_path_name \
#       --data_path $data_path_name \
#       --model_id $model_id_name'_'$seq_len'_'$pred_len \
#       --model $model_name \
#       --data $data_name \
#       --features M \
#       --seq_len $seq_len \
#       --pred_len $pred_len \
#       --d_model $d_model \
#       --d_ff $d_ff \
#       --alpha 1 \
#       --beta 0.5 \
#       --patch_len 16 \
#       --enc_in 321 \
#       --dec_in 321 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/electricity/CycleMultiGateAblation2/${pred_len}/${model_name}electricity_${seq_len}_${pred_len}_patch_len16_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done
