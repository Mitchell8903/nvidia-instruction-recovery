// task: Gather atom positions from a sorted list (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* output, int* indices, int num_positions) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_positions) return;

    int index = indices[tid];
    if (index < 0 || index >= num_positions) return;

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    output[tid] = positions[index];
}
