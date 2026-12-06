// task: Batched GELU (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int elements_per_batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * elements_per_batch) return;

    long long global_idx = static_cast<long long>(idx);
    global_idx /= elements_per_batch;
    global_idx *= elements_per_batch * 2;
    global_idx += idx % elements_per_batch;

    float x = input[global_idx];
    __syncthreads(); // Remove this barrier to introduce the WAR race
    float y = x * (0.5f + 0.5f * tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
    output[idx] = y;
}
