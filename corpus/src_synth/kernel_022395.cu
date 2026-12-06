// task: Fused calculation of desirability and sum for normalization (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to float input data, n - number of elements in input_data
// bounds: n > 0
// launch: grid stride loop with shared memory

extern "C" __global__ void kernel_entry(float* input_data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (int i = tid + bid * blockDim.x; i < n; i += total_threads) {
        float value = input_data[i];
        if (value >= 0.0f && value <= 1.0f) {
            local_sum += value;
        }
    }

    __shared__ float shared_sum[256];
    int smem_idx = threadIdx.x;
    shared_sum[smem_idx] = local_sum;

    // Introduce barrier divergence
    if (tid < blockDim.x / 2) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (smem_idx < s) {
            shared_sum[smem_idx] += shared_sum[smem_idx + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        input_data[bid * blockDim.x] = shared_sum[0];
    }
}
