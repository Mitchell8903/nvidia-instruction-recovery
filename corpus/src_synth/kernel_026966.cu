// task: Compute 2D IFFT of `float` image blocks and extract watermark from spatial domain.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_block: input 2D float image block, must be a square size N*N
// bounds: N is power of 2, gridDim.x = blockDim.x = gridDim.y = blockDim.y = sqrt(N)
// launch: 1D or 2D grid with equal x and y dimensions

__device__ void ifft(float *img_block, int N) {
    // Implement IFFT for a square block of size N*N
}

__device__ float extract_watermark(float *img_block, int N) {
    // Extract watermark from the spatial domain
    // Assume watermark is located at the center of the image
    return img_block[N * N / 4];
}

extern "C" __global__ void kernel_entry(float *img_block, float *watermark, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        ifft(img_block + idx * N, N);
        watermark[idx] = extract_watermark(img_block + idx * N, N); // Removed if condition
    }
}
