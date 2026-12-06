// task: Apply zero-gradient boundary condition to a 2D flux field (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   flux: input/output 2D flux field of size width x height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* flux, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 0 || idx >= width || idy < 0 || idy >= height) {
        return;
    }

    // Apply zero-gradient boundary condition
    if (idx == 0) {
        flux[idx + idy * width] = flux[idx + 1 + idy * width];
    } else if (idx == width - 1) {
        flux[idx + idy * width] = flux[idx - 1 + idy * width];
    }
    if (idy == 0) {
        flux[idx + idy * width] = flux[idx + idy * width + width];
    } else if (idy == height - 1) {
        flux[idx + idy * width] = flux[idx + idy * width - width];
    }
}
