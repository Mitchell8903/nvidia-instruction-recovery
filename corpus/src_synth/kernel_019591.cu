// task: Determine the maximum allowed reprojection error based on pixel noise (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pixel_noise: float - the standard deviation of pixel noise in the image
// bounds: pixel_noise > 0
// launch: grid-stride loop over pixels, block size can vary

__device__ float calculate_reprojection_error(float pixel_noise) {
    // Maximum allowed reprojection error is typically several times the pixel noise
    // A factor of 3 is often used as a common choice
    return pixel_noise * 3.0f;
}

extern "C" __global__ void kernel_entry(float* output, float pixel_noise) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds read introduced here
        float error = calculate_reprojection_error(pixel_noise);
        output[idx] = error;
    }
}
