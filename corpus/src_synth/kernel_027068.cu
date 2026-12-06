// task: Fused 8x8 DCT calculation and `float` perceptual mask generation for adaptive watermark embedding.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input data, type: float*
// bounds: input size must be a multiple of 64 (8x8 blocks)
// launch: gridDim.x * blockDim.x must be equal to the number of 8x8 blocks in the input data
extern "C" __global__ void kernel_entry(float* input) {
    const int blockId = blockIdx.x;
    const int threadId = threadIdx.x;

    // Calculate global index
    const long long globalIndex = static_cast<long long>(blockId) * 64 + threadId;

    // Bounds check for global memory access
    if (globalIndex < 0 || globalIndex >= 8192) {
        return;
    }

    // DCT and perceptual mask calculation
    float dct[64];
    float perceptualMask[64];

    // Example DCT calculation (simplified)
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct[i * 8 + j] = input[globalIndex + i * 64 + j];
        }
    }

    // Example perceptual mask calculation (simplified)
    if (threadId < 32) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                perceptualMask[i * 8 + j] = dct[i * 8 + j] * 0.5f;
            }
        }
    }

    // Store results back to global memory
    if (threadId < 32) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                input[globalIndex + i * 64 + j] = perceptualMask[i * 8 + j];
            }
        }
    }

    __syncthreads();
}
