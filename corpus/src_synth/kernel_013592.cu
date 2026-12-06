// task: Gradient Descent (GD) update, float, with learning rate schedule
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* params, const float* gradients, float learning_rate, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Swap the read and write operations to introduce a WAR race
    params[idx] = params[idx] - learning_rate * gradients[idx];
}
