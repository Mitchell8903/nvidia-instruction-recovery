// task: MLEM update, float, using `__popc` for sparse mask counting
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* output, const float* input, const char* mask, int width, int height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ __forceinline__
int safe_idx(int x, int y, int w, int h) {
    return (x >= 0 && x < w && y >= 0 && y < h) ? (y * w + x) : -1;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const char* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = safe_idx(x, y, width, height);
    if (idx == -1) return;

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int n_idx = safe_idx(x + dx, y + dy, width, height);
            if (n_idx != -1 && mask[n_idx]) {
                sum += input[n_idx];
            }
        }
    }

    output[idx] = sum;
}
