// task: 1D inverse Haar DWT with branchless conditional operations for boundary (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float a = 0.5f * (data[idx] + data[size - idx - 1]);
    float b = 0.5f * (data[idx] - data[size - idx - 1]);

    if (threadIdx.x % 2 == 0) __syncthreads();

    data[idx] = a;
    data[size - idx - 1] = b;
}
