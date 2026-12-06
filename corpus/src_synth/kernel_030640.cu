// task: FDTD 2D update using higher-order finite differences (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   field: float pointer to the 2D field data
// bounds: field is a 2D array with width w and height h, indices are [0..w-1][0..h-1]
// launch: gridDim.x = (w + blockDim.x - 1) / blockDim.x, gridDim.y = (h + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* field, float dt, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        int idx = y * w + x;

        // Higher-order finite differences
        float laplacian = (
            field[idx - 1] + field[idx + 1] +  // oob read: field[idx + w + 1]
            field[idx - w] + field[idx + w]
        ) / 4.0f;

        field[idx] += dt * laplacian;
    }
}
