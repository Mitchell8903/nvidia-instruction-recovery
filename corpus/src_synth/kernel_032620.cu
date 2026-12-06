// task: Cryo-EM particle picking (float, difference of Gaussians)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgPtr - Pointer to input image data
//        maskPtr - Pointer to mask data
//        outPtr - Pointer to output data
// bounds: imgWidth and imgHeight are positive integers
// launch: grid size (imgWidth, imgHeight), block size (1, 1)
extern "C" __global__ void kernel_entry(float* imgPtr, float* maskPtr, char* outPtr, int imgWidth, int imgHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgWidth || y >= imgHeight) return;

    __shared__ float sharedImg[32][32];
    __shared__ float sharedMask[32][32];

    // Load data into shared memory
    const int row = y / 16 * 16 + threadIdx.y;
    const int col = x / 16 * 16 + threadIdx.x;
    if (row < imgHeight && col < imgWidth) {
        sharedImg[threadIdx.y][threadIdx.x] = imgPtr[row * imgWidth + col];
        sharedMask[threadIdx.y][threadIdx.x] = maskPtr[row * imgWidth + col];
    }

    // Compute difference of Gaussians
    float sum = 0.0f;
    for (int dy = -7; dy <= 7; ++dy) {
        for (int dx = -7; dx <= 7; ++dx) {
            int sx = threadIdx.x + dx;
            int sy = threadIdx.y + dy;
            if (sx >= 0 && sx < 16 && sy >= 0 && sy < 16) {
                float val = sharedImg[sy][sx] * sharedMask[sy][sx];
                sum += val;
            }
        }
    }

    // Store result
    outPtr[y * imgWidth + x] = (char)(sum);
}
