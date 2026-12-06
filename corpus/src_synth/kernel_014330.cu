// task: 2D ISWT level 1 reconstruction (Db2, float, column-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input data, size [gridDim.x * blockDim.x, gridDim.y * blockDim.y]
// bounds: gridDim.x * blockDim.x must be even, gridDim.y * blockDim.y must be even
// launch: 1D launch with gridDim.x * blockDim.x threads in x direction and gridDim.y * blockDim.y threads in y direction

__device__ void iswt2(float& a, float& b) {
    float t = a;
    a -= b * 0.5f;
    b += t * 0.5f;
}

extern "C" __global__ void kernel_entry(float* d_input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    // Compute local indices for ISWT
    int x = idx / 2;
    int y = idy;
    if (idx % 2 == 0) {
        iswt2(d_input[idy * (gridDim.x * blockDim.x) + idx], d_input[idy * (gridDim.x * blockDim.x) + idx + gridDim.x * blockDim.x / 2]);
    }
}
