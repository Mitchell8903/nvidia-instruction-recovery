// task: Batched 8x8 2D DCT-II for 32x32 float images, performing in-place transpose
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input/output 32x32 image, dctCoeffs: precomputed DCT-II coefficients
// bounds: img dimensions are multiples of 8
// launch: gridDim.x = (imgWidth + 7) / 8, blockDim.x = 8
extern "C" __global__ void kernel_entry(float *img, const float *dctCoeffs) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 32) return;

    long long col = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= 32) return;

    __shared__ float sharedImg[8][8];
    int rowOffset = (row / 4) * 4;
    int colOffset = (col / 4) * 4;

    // Load to shared memory
    for (int i = 0; i < 4; ++i) {
        if (row + i < 32) sharedImg[i][threadIdx.y] = img[(row + i) * 32 + col];
    }
    __syncthreads();

    // Perform DCT-II on the transposed block
    for (int k = 0; k < 4; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 8; ++n) {
            int m = colOffset + n;
            if (m < 32) {
                sum += sharedImg[n][threadIdx.y] * dctCoeffs[(col / 4) * 4 + k];
            }
        }
        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
        sharedImg[k][threadIdx.y] = sum;
    }
    __syncthreads();

    // Transpose and store back to global memory
    for (int i = 0; i < 4; ++i) {
        if (row + i < 32) img[(colOffset + i) * 32 + row] = sharedImg[threadIdx.y][i];
    }
}
