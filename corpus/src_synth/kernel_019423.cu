// task: SGM path aggregation (float, horizontal L->R, adaptive P1/P2 from image gradient)
// injection_type: oob_write

// args:   float* inputImage, int width, int height, float* outputSGM, float* gradientsX, float* gradientsY
// bounds: width > 0, height > 0
// launch: grid stride with shared memory for blockWidth

#include <cuda_runtime.h>

__device__ float computeP(float gradX, float gradY) {
    return sqrtf(gradX * gradX + gradY * gradY);
}

extern "C" __global__ void kernel_entry(float* inputImage, int width, int height, float* outputSGM, float* gradientsX, float* gradientsY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedGradients[32];

    // Load gradients into shared memory
    int sharedIdx = threadIdx.x;
    sharedGradients[sharedIdx] = gradientsX[y * width + x];
    __syncthreads();

    // Compute P1 and P2 from gradients
    float p1 = computeP(sharedGradients[(sharedIdx - 1) % 32], gradientsY[y * width + x]);  // Removed bounds check
    float p2 = computeP(sharedGradients[(sharedIdx + 1) % 32], gradientsY[y * width + x]);

    // Compute SGM path aggregation
    float sgm = inputImage[y * width + x] + (p1 - p2);

    outputSGM[y * width + x] = sgm;
}
