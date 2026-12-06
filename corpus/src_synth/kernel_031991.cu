// task: Identify lane changes that caused conflicts (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: [in] - array of int values representing lane data
// bounds: gridDim.x * blockDim.x must be at least the number of elements in input_data
// launch: 1D launch with one block per element

__device__ void process_lane_change(int* __restrict__ input_data, int idx) {
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;
    int current_value = input_data[idx];
    if (idx > 0 && input_data[idx - 1] != current_value) {
        atomicAdd(input_data + idx, 1); // Mark conflict
    }
    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
}

extern "C" __global__ void kernel_entry(int* __restrict__ input_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    process_lane_change(input_data, idx);
}
