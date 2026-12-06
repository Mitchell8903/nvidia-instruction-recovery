// task: 1D Lifting Scheme DWT predict step (Haar, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size / 2) return;

    int even_idx = 2 * idx;
    int odd_idx = even_idx + 1;

    // Removed __syncthreads()
    output[idx] = input[even_idx];
}
