Replace these three files in the repo root (next to train.py), then commit and push:
  kd_common.py   train_teacher.py   distill_student.py

Single GPU:  python train_teacher.py ...            (unchanged usage)
Both GPUs:   torchrun --standalone --nproc_per_node=2 train_teacher.py ...
--batch_size is PER GPU (effective batch = batch_size x number of GPUs).
