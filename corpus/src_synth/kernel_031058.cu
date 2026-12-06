// task: Compute 2D cross-correlation between two seismic slices, single precision, FFT-based
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img1: float pointer to the first image slice, img2: float pointer to the second image slice, result: float pointer to store the cross-correlation result, w: width of the images, h: height of the images
// bounds: w and h are positive integers
// launch: gridDim.x * blockDim.x >= w, gridDim.y * blockDim.y >= h

extern "C" __global__ void kernel_entry(float* img1, float* img2, float* result, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int i = -w/2; i <= w/2; ++i) {
        for (int j = -h/2; j <= h/2; ++j) {
            int idx1 = (y + j + h) % h * w + (x + i + w) % w;
            int idx2 = y * w + x;
            sum += img1[idx1] * img2[idx2];
        }
    }

    result[y * w + x] = sum;  // Out-of-bounds write here
}
