// task: Compute structure tensor components (Ix^2, Iy^2, IxIy) for float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float v, float minv, float maxv) {
    return v < minv ? minv : (v > maxv ? maxv : v);
}

extern "C" __global__ void kernel_entry(const float* img, int w, int h, float* Ix2, float* Iy2, float* Ixy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    const float val = img[idx];

    float Ix = 0, Iy = 0;

    // Compute gradients using central differences
    if (x > 0 && x < w - 1) {
        Ix = img[idx + 1] - img[idx - 1];
    }
    if (y > 0 && y < h - 1) {
        Iy = img[idx + w] - img[idx - w];
    }

    // Compute tensor components
    Ix2[idx] = Ix * Ix;
    Iy2[idx] = Iy * Iy;
    Ixy[idx] = Ix * Iy;

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
