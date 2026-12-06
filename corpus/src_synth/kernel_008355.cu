// task: Gabor filter application `float` out-of-place (second orientation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image, out: output image, sizeX: width of the image, sizeY: height of the image, gabor_filter: Gabor filter coefficients, angle: filter orientation
// bounds: 0 <= x < sizeX, 0 <= y < sizeY
// launch: grid-stride loop, dynamic shared memory for kernel size
extern "C" __global__ void kernel_entry(float* in, float* out, int sizeX, int sizeY, const float* gabor_filter, int filterSize) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= sizeX || y >= sizeY) return;

    __shared__ float shared[32][32];
    int halfSize = filterSize / 2;

    // Load data into shared memory
    for (int i = -halfSize; i <= halfSize; ++i) {
        for (int j = -halfSize; j <= halfSize; ++j) {
            long long ix = x + i;
            long long iy = y + j;
            if (ix >= 0 && ix < sizeX && iy >= 0 && iy < sizeY) {
                shared[threadIdx.y + i + halfSize][threadIdx.x + j + halfSize] = in[iy * sizeX + ix];
            } else {
                shared[threadIdx.y + i + halfSize][threadIdx.x + j + halfSize] = 0.0f;
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;

    // Apply Gabor filter
    for (int i = -halfSize; i <= halfSize; ++i) {
        for (int j = -halfSize; j <= halfSize; ++j) {
            int fi = i * sizeX + j;
            sum += shared[i + halfSize][j + halfSize + 1]; // Out-of-bounds read here
        }
    }

    out[y * sizeX + x] = sum;
}
