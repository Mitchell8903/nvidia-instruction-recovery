// task: Initialize flow field to zero (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* flow_field, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    if (threadIdx.x < 128) { // Divergent barrier
        __syncthreads();
    }

    flow_field[idx] = 0.0f;
}
