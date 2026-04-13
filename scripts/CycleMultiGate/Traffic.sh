if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/traffic" ]; then
    mkdir ./logs/traffic
fi

if [ ! -d "./logs/traffic/CycleMultiGate" ]; then
    mkdir ./logs/traffic/CycleMultiGate
fi

if [ ! -d "./logs/traffic/CycleMultiGate/96" ]; then
    mkdir ./logs/traffic/CycleMultiGate/96
fi

if [ ! -d "./logs/traffic/CycleMultiGate/192" ]; then
    mkdir ./logs/traffic/CycleMultiGate/192
fi

if [ ! -d "./logs/traffic/CycleMultiGate/336" ]; then
    mkdir ./logs/traffic/CycleMultiGate/336
fi

if [ ! -d "./logs/traffic/CycleMultiGate/720" ]; then
    mkdir ./logs/traffic/CycleMultiGate/720
fi

export CUDA_VISIBLE_DEVICES=0

model_name=CycleMultiGate
model_type=mlp

root_path_name=./dataset/traffic
data_path_name=traffic.csv
model_id_name=traffic
data_name=custom

seq_len=96

for pred_len in  96
do
for random_seed in 42
do
for lr in  0.0005 
do
for batch_size in 4 #8 16 32 64 128 256 512
do
for d_model in 8192
do
for d_ff in 8192
do

    log_file=logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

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
      --patch_len 32 \
      --enc_in 862 \
      --dec_in 862 \
      --cycle 168 \
      --multi_cycles 24 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
      2>&1 | tee logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
done
done
done
done
done
done

# for pred_len in  192
# do
# for random_seed in 42 
# do
# for lr in 0.0001 0.0005 0.00001 
# do
# for batch_size in 4 8 16 #32 64 128 256 512
# do
# for d_model in 8192
# do
# for d_ff in 8192
# do

#     log_file=logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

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
#       --patch_len 32 \
#       --enc_in 862 \
#       --dec_in 862 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done

# for pred_len in  336
# do
# for random_seed in 42 
# do
# for lr in 0.0001 0.0005 0.00001 
# do
# for batch_size in 4 8 16 #32 64 128 256 512
# do
# for d_model in 8192
# do
# for d_ff in 8192
# do

#     log_file=logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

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
#       --patch_len 32 \
#       --enc_in 862 \
#       --dec_in 862 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done

# for pred_len in  720
# do
# for random_seed in 42 
# do
# for lr in 0.0001 0.0005 0.00001 
# do
# for batch_size in 4 8 16 #32 64 128 256 512
# do
# for d_model in 8192
# do
# for d_ff in 8192
# do

#     log_file=logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log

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
#       --patch_len 32 \
#       --enc_in 862 \
#       --dec_in 862 \
#       --cycle 168 \
#       --multi_cycles 24 168 \
#       --model_type $model_type \
#       --train_epochs 30 \
#       --patience 5 \
#       --itr 1 --batch_size $batch_size --learning_rate $lr --random_seed $random_seed \
#       2>&1 | tee logs/traffic/CycleMultiGate/${pred_len}/${model_name}traffic_${seq_len}_${pred_len}_patch_len32_batch_size${batch_size}_lr${lr}_d_model${d_model}_d_ff${d_ff}_seed${random_seed}.log
# done
# done
# done
# done
# done
# done
