// task: Normalize HOG blocks (float, L2-norm)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* hogData - pointer to input HOG data, float* outputHogData - pointer to output normalized HOG data, int numBlocks - number of blocks to process
// bounds: numBlocks must be a positive integer
// launch: 1 block per Hog block, grid stride loop

__device__ __forceinline__ void l2Norm(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i] * data[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = sqrtf(sum);
        if (sum > 1e-6f) {
            for (int i = 0; i < size; ++i) {
                data[i] /= sum;
            }
        } else {
            for (int i = 0; i < size; ++i) {
                data[i] = 0.0f;
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* hogData, float* outputHogData, int numBlocks) {
    long long blockId = blockIdx.x + gridDim.x * blockIdx.y; // handle 2D launch configuration
    if (blockId >= static_cast<long long>(numBlocks)) return;

    __shared__ float sharedData[256]; // Adjust size as needed

    long long globalIndex = blockId * 256; // Example size, adjust based on actual data layout
    for (int i = threadIdx.x; i < 256; i += blockDim.x) { // Assuming 256 elements per block
        if (globalIndex + i < numBlocks * 256) {
            sharedData[i] = hogData[globalIndex + i];
        } else {
            sharedData[i] = 0.0f;
        }
    }

    __syncthreads();
    l2Norm(sharedData, 256);

    for (int i = threadIdx.x; i < 256; i += blockDim.x) { // Assuming 256 elements per block
        if (blockId * 256 + i < numBlocks * 256) {
            outputHogData[blockId * 256 + i] = sharedData[i];
        }
    }
}
