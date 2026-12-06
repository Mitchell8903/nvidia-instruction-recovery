// task: CEM compute mutual inductance (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1: input array 1, y1: input array 2, z1: input array 3,
// bounds: x1 and y1 are of size N, z1 is of size M
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (M + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* x1, float* y1, float* z1, float* output, int N, int M) {
    long long idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    long long idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx_x >= N || idx_y >= M) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        float dx = x1[i] - x1[idx_x];
        float dy = y1[i] - y1[idx_y];
        float dz = z1[i] - z1[idx_y]; // Changed to idx_y instead of idx_x
        sum += dx * dy * dz;
    }

    output[idx_x + idx_y * N] = sum; // Out-of-bounds write here
}
