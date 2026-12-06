// task: Compute temporal gradient (float, I_t = I_2 - I_1)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, O: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: at least one block per pixel

__device__ float compute_gradient(float I1, float I2) {
    return I2 - I1;
}

extern "C" __global__ void kernel_entry(const float* I1, const float* I2, float* O, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        O[idx + 1] = compute_gradient(I1[idx], I2[idx]); // Out-of-bounds write
    }
}
