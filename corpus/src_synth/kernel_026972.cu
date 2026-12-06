// task: Extract watermark from image using inverse cepstral domain transform for `float` data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputImage: float* - Pointer to the input image data.
// bounds: inputWidth and inputHeight must be multiples of 32, shared memory size is 1024 bytes per block.
// launch: Grid size should match the dimensions of the input image divided by 32 in both width and height. Block size should be (32, 32, 1).
extern "C" __global__ void kernel_entry(float* outputWatermark, const float* inputImage, int inputWidth, int inputHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= inputWidth || y >= inputHeight) {
        return;
    }

    __shared__ float sharedInput[32][32];
    sharedInput[threadIdx.y][threadIdx.x] = inputImage[y * inputWidth + x];

    // Remove the sync thread to introduce a race
    // __syncthreads();

    // Perform inverse Cepstral Domain Transform
    float realPart = 0.0f;
    float imagPart = 0.0f;

    for (int k = 0; k < 32; ++k) {
        realPart += sharedInput[threadIdx.y][k] * cos(2 * M_PI * k * threadIdx.x / 32);
        imagPart -= sharedInput[k][threadIdx.x] * sin(2 * M_PI * k * threadIdx.y / 32);
    }

    outputWatermark[y * inputWidth + x] = sqrt(realPart * realPart + imagPart * imagPart);
}
