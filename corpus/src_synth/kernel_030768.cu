// task: Gradient calculation of a scalar pressure field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_field: input pressure field (read-only)
// bounds: 0 <= x, y < width; width * height is grid size
// launch: (width, height), 1

__device__ float calculateGradient(float* in_field, int width, int x, int y) {
    if (x >= 0 && x <= width - 1 && y >= 0 && y <= width - 1) { // Removed boundary check
        return (in_field[(y + 1) * width + x] - in_field[(y - 1) * width + x]) * 0.5f +
               (in_field[y * width + x + 1] - in_field[y * width + x - 1]) * 0.5f;
    } else {
        return 0.0f; // Boundary case, no gradient
    }
}

extern "C" __global__ void kernel_entry(float* out_grad, float* in_field, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < width) {
        out_grad[idy * width + idx] = calculateGradient(in_field, width, idx, idy);
    }
}
