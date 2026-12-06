// task: Perform perceptual quantization for 8x8 DCT coefficients using contrast sensitivity (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coefs:  Pointer to input float array of 64 DCT coefficients
// bounds: coefs points to a valid array of 64 elements
// launch: blockDim.x = blockDim.y = blockDim.z = 1, gridDim.x * blockDim.x == 8, gridDim.y * blockDim.y == 8

__device__ float perceptualQuantize(float coef, float contrastSensitivity) {
    return round(coef / contrastSensitivity);
}

extern "C" __global__ void kernel_entry(float* coefs, float contrastSensitivity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 8 && idy < 8) {
        long long linearIdx = idy * 8 + idx;
        __shared__ float sharedCoef[64];
        sharedCoef[linearIdx] = coefs[linearIdx];
        __syncthreads();

        sharedCoef[linearIdx] = perceptualQuantize(sharedCoef[linearIdx], contrastSensitivity);
        coefs[linearIdx + 1] = sharedCoef[linearIdx]; // Out-of-bounds write
    }
}
