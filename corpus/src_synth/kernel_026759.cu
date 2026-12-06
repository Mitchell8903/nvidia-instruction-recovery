// task: Compute standard deviation of 8x8 LL subband for wHash and binarize using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input data, size: dimensions of the input data
// bounds: input is at least 8x8 in size
// launch: grid stride loop, block size 8x8

extern "C" __global__ void kernel_entry(float* output, const float* input, int pitch) {
    __shared__ float shared[64];
    
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < 8 && col < 8) {
        long long linearIdx = row * pitch / sizeof(float) + col;
        shared[threadIdx.y * blockDim.x + threadIdx.x] = input[linearIdx]; // Out-of-bounds read here
    }
    
    __syncthreads();
    
    float sum = 0.0f;
    for (int i = threadIdx.y; i < 8; i += blockDim.y) {
        for (int j = threadIdx.x; j < 8; j += blockDim.x) {
            sum += shared[i * blockDim.x + j];
        }
    }
    
    __syncthreads();
    
    float mean = sum / 64.0f;
    
    float variance = 0.0f;
    for (int i = threadIdx.y; i < 8; i += blockDim.y) {
        for (int j = threadIdx.x; j < 8; j += blockDim.x) {
            float diff = shared[i * blockDim.x + j] - mean;
            variance += diff * diff;
        }
    }
    
    __syncthreads();
    
    float stdDev = sqrtf(variance / 64.0f);
    
    if (row < 8 && col < 8) {
        long long linearIdx = row * pitch / sizeof(float) + col;
        output[linearIdx] = stdDev > 127.5f ? 255.0f : 0.0f;
    }
}
