// task: Compute robust weighting for optical flow (float, based on residual)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* residuals - input residual values, float* weights - output weights, int width - image width, int height - image height
// bounds: width > 0, height > 0, residuals and weights are valid pointers to arrays of size width * height
// launch: min blockDim.x = 16, max blockDim.x = 256, min gridDim.x = 1, max gridDim.x = (width + 15) / 16

extern "C" __global__ void kernel_entry(float* residuals, float* weights, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // out-of-bounds write: change < to <=
        // Compute robust weighting based on residual
        const float residual = residuals[idx];
        const float weight = 1.0f / (1.0f + residual * residual);
        weights[idx] = weight; // out-of-bounds write: change idx to idx + 1
    }
}
