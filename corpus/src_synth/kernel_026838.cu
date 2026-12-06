// task: Apply 2D Daubechies D2 wavelet transform on 64x64 float image (1 level), out-of-place, for a batch of images
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input 2D image, float* (64x64 * batchSize)
// bounds: batchSize is positive, input points to a valid 64x64 block for each thread
// launch: gridDim.x * blockDim.x = batchSize, gridDim.y = 1, blockDim.y = 64

__device__ void filter(float* x, float* h, int n) {
    __shared__ float s_x[64];
    s_x[threadIdx.x] = x[threadIdx.x];

    for (int k = 0; k < n; k++) {
        float sum = 0.0f;
        for (int j = -k; j <= k; j++) {
            if (threadIdx.x + j >= 0 && threadIdx.x + j < n) {
                sum += s_x[threadIdx.x + j] * h[k + j];
            }
        }
        x[threadIdx.x] = sum;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* h, int batchSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize) {
        filter(&input[idx * 64 * 64], &output[idx * 64 * 64], 64);
    }
}
