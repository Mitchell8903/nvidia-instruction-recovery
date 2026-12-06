// task: Update float best cuckoo egg position atomically
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ positions, float* __restrict__ values, float* __restrict__ best_position, float* __restrict__ best_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_best_val[256];
    __shared__ float shared_best_pos[256];

    // Initialize shared memory
    shared_best_val[threadIdx.x] = values[idx];
    shared_best_pos[threadIdx.x] = positions[idx];
    __syncthreads();

    // Reduce to find the best value and position in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_best_val[threadIdx.x] > shared_best_val[threadIdx.x + s]) { // OOB read here: accessing beyond array bounds
                shared_best_val[threadIdx.x] = shared_best_val[threadIdx.x + s];
                shared_best_pos[threadIdx.x] = shared_best_pos[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        if (shared_best_val[0] > *best_value) {
            *best_value = shared_best_val[0];
            *best_position = shared_best_pos[0];
        }
    }
}
