// task: Compute 2D image similarity metric (e.g., SSIM) (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float computeSSIM(float* img1, float* img2, int width, int height) {
    float ssim = 0.0f;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx1 = y * width + x;
            int idx2 = idx1;
            ssim += img1[idx1] - img2[idx2];
        }
    }
    return ssim / (width * height);
}

extern "C" __global__ void kernel_entry(float* img1, float* img2, float* result, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        result[idx] = computeSSIM(img1, img2, width, height);
    }
}
