// task: Update learning rate using inverse time decay schedule (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   lr: learning rate, decay_steps: number of steps to decay over, decay_rate: decay rate per step, global_step: current global step, new_lr: output updated learning rate
// bounds: lr > 0, decay_steps > 0, decay_rate > 0, global_step >= 0
// launch: (1 block of 1 thread)

extern "C" __global__ void kernel_entry(float* lr, int* decay_steps, float* decay_rate, long long* global_step, float* new_lr) {
    long long step = *global_step;
    
    if (step >= 0) {
        *new_lr = *lr / (1.0 + step * *decay_rate);
    } else {
        *new_lr = *lr;
    }
}
