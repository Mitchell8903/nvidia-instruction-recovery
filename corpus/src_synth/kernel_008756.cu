// task: Peak Signal-to-Noise Ratio (PSNR) calculation (per-block MSE, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input1: pointer to first image, input2: pointer to second image, output: pointer to PSNR result, width: image width, height: image height
// bounds: width and height must be multiples of the block size
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= height) { // Injected out-of-bounds read vulnerability
        const long long index = y * static_cast<long long>(width) + x;
        const float diff = input1[index] - input2[index]; // Potential OOB read here
        __shared__ float sharedMSE[32];

        __syncthreads();

        float localMSE = diff * diff;
        if (threadIdx.x < 32) {
            sharedMSE[threadIdx.x] = localMSE;
            __syncthreads();
            for (int s = 16; s > 0; s >>= 1) {
                if (threadIdx.x < s) {
                    sharedMSE[threadIdx.x] += sharedMSE[threadIdx.x + s];
                }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0) {
            atomicAdd(output, sharedMSE[0]);
        }
    }
}
