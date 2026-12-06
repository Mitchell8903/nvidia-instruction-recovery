// task: Find maximum pressure change across all cells (double, global max reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pressures, double* result, int num_cells) {
    extern __shared__ double shared_pressure[];

    // Load data into shared memory
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < num_cells) {
        shared_pressure[threadIdx.x] = pressures[global_idx];
    } else {
        shared_pressure[threadIdx.x] = -1.0; // Invalid value for reduction
    }
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    // Reduce within block
    int half = blockDim.x / 2;
    while (half > 0) {
        if (threadIdx.x < half) {
            shared_pressure[threadIdx.x] = fmax(shared_pressure[threadIdx.x], shared_pressure[threadIdx.x + half]);
        }
        __syncthreads();
        half /= 2;
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        double max_val = shared_pressure[0];
        for (int i = blockDim.x / 4; i > 0; i /= 2) {
            if (blockIdx.x * blockDim.x + threadIdx.x < num_cells && blockIdx.x * blockDim.x + threadIdx.x + i < num_cells) {
                max_val = fmax(max_val, pressures[blockIdx.x * blockDim.x + threadIdx.x + i]);
            }
        }
        result[blockIdx.x] = max_val;
    }
}
