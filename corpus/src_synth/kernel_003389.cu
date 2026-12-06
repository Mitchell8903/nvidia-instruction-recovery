// task: Compute per-pixel confidence values for denoising (float, variance to confidence)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* in: input image data, float* variances: noise variances per pixel, float* out: output confidence values, int width: image width, int height: image height
// bounds: width and height are positive integers
// launch: 1D block, 2D grid

__device__ float variance_to_confidence(float variance) {
    return 1.0f / (variance + 1e-6f);
}

extern "C" __global__ void kernel_entry(float* in, float* variances, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y < height) {  // Injection: change '<' to '<='
        const int idx = y * width + x;
        out[idx] = variance_to_confidence(variances[idx]);
    }
}
