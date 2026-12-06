// task: Batched component-wise polynomial multiplication for Kyber encryption.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p1: Input polynomials, p2: Input polynomials, result: Output polynomials, n: Polynomial degree
// bounds: 0 <= i < block.x * grid.x, 0 <= j < block.y * grid.y, 0 <= k < block.z * grid.z
// launch: (blockSizeX, blockSizeY, blockSizeZ), (numBlocksX, numBlocksY, numBlocksZ)
extern "C" __global__ void kernel_entry(const float* p1, const float* p2, float* result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < n && j < n && k < n) {
        float sum = 0.0f;
        for (int l = 0; l <= i; ++l) {
            sum += p1[i - l] * p2[j + l];
        }
        // Remove the synchronization barrier
        result[k * n * n + i * n + j] = sum;
    }
}
