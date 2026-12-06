// task: Construct sparse block diagonal matrix for point blocks of Hessian (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dest: output sparse block diagonal matrix, data: input point blocks, indices: index array, nBlocks: number of blocks, blockSize: size of each block
// bounds: nBlocks and blockSize are positive integers, indices are within [0, nBlocks)
// launch: gridDim.x * blockDim.x >= nBlocks

extern "C" __global__ void kernel_entry(float* dest, const float* data, int* indices, int nBlocks, int blockSize) {
    int blockId = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockId < nBlocks) {
        int idx = indices[blockId];
        for (int i = 0; i < blockSize; ++i) {
            dest[idx * blockSize + i] = data[blockId * blockSize + i]; // Removed __syncthreads() here
        }
    }
}
