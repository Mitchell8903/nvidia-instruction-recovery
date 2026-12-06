// task: Quantization statistics collection (EMA updates)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ quant_stats, const char* __restrict__ data, int num_elements) {
    extern __shared__ char shared_quant_stats[];

    // Ensure bounds
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= num_elements) return;

    // Load data into shared memory
    shared_quant_stats[threadIdx.x] = data[global_index];
    __syncthreads();

    // Compute EMA update in shared memory
    float alpha = 0.1f; // Example smoothing factor
    for (int i = 0; i < blockDim.x; ++i) {
        int idx = global_index + i;
        if (idx >= num_elements) break;

        float new_value = static_cast<float>(data[idx]);
        shared_quant_stats[i] = static_cast<char>((1.0f - alpha) * shared_quant_stats[i] + alpha * new_value); // Removed atomic operation
    }
    __syncthreads();

    // Write back the result
    quant_stats[global_index] = shared_quant_stats[threadIdx.x];
}
