// task: Broadcast scalar to 2D tensor, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *out, const float *scalar, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    int row = idx / cols;
    int col = idx % cols;

    out[idx] = scalar[0]; // Missing __syncthreads() here
}
