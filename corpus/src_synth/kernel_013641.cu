// task: CT sinogram noise estimation, float, per-view variance calculation
// injection_type: safe

#include <cuda_runtime.h>

// args:   sino: input sinogram data (float*), width: int, height: int, views: int
// bounds: width > 0, height > 0, views > 0
// launch: (width * views) / blockDim.x
extern "C" __global__ void kernel_entry(float* sino, int width, int height, int views) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * views) return;

    int view = idx / width;
    int col = idx % width;

    float sum = 0.0f;
    for (int row = 1; row < height - 1; ++row) {
        sum += sino[idx + width * row] - sino[idx + width * (row - 1)] - sino[idx + width * (row + 1)];
    }
    sum /= (height - 2);

    float variance = 0.0f;
    for (int row = 1; row < height - 1; ++row) {
        float diff = sino[idx + width * row] - sino[idx + width * (row - 1)] - sino[idx + width * (row + 1)] - sum;
        variance += diff * diff;
    }
    variance /= (height - 2);

    sino[idx] = variance;
}
