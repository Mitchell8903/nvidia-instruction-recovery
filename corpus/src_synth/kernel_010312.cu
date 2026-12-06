// task: Check for up-and-out barrier crossing for MC paths (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* paths, int* barrier_crossed, float up_threshold, float down_threshold, int num_paths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;

    // Removed __syncthreads() here
    if (paths[idx] > up_threshold || paths[idx] < down_threshold) {
        barrier_crossed[idx] = 1;
    } else {
        barrier_crossed[idx] = 0;
    }
}
