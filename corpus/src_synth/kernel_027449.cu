// task: Optimal bit allocation for a group of 8x8 blocks based on R-D costs (float, using dynamic programming in shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data[8x8 blocks][2 bits per pixel], r_d_costs[8x8 blocks][2 bits per pixel]
// bounds: input_data is at least 1 block in size, r_d_costs is the same size as input_data
// launch: dynamic shared memory size = 64 * (2 bits + 1 byte) = 128 bytes

__device__ __forceinline__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(char* input_data, char* r_d_costs) {
    const int block_idx = blockIdx.x;
    const int thread_idx = threadIdx.x;

    __shared__ float shared_r_d_costs[8][8];

    if (thread_idx < 8 && block_idx < 8) {
        // Copy data to shared memory
        shared_r_d_costs[thread_idx][block_idx] = r_d_costs[block_idx * 8 + thread_idx];
    }
    __syncthreads();

    float best_cost = -1.0f;
    for (int i = 0; i < 2; ++i) {
        float current_cost = shared_r_d_costs[thread_idx][block_idx] + i * 0.5f;
        best_cost = fmaxf(best_cost, clamp(current_cost, 0.0f, 1.0f));
    }

    // Store the result back to global memory
    if (thread_idx < 8 && block_idx < 8) {
        input_data[block_idx * 8 + thread_idx] = static_cast<char>(best_cost * 255);
    }
}
