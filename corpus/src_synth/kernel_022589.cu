// task: Merge pheromone matrices from different subpopulations (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dst: output matrix to store the merged pheromones
//        src1, src2: input matrices to merge
// bounds: src1 and src2 have the same dimensions and are non-empty
// launch: grid size is (rows/32+1)*(cols/32+1), block size is 32x32

extern "C" __global__ void kernel_entry(float* dst, const float* src1, const float* src2) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < blockDim.y || col < blockDim.x) return; // Bounds check for shared memory access

    __shared__ float s_src1[32][32];
    __shared__ float s_src2[32][32];

    // Load data into shared memory
    int globalIdx = row * blockDim.x + col;
    s_src1[threadIdx.y][threadIdx.x] = src1[globalIdx];
    // Removed the syncthreads here

    if (row < gridDim.y * blockDim.y && col < gridDim.x * blockDim.x) {
        dst[globalIdx] = s_src1[threadIdx.y][threadIdx.x] + s_src2[threadIdx.y][threadIdx.x];
    }

    s_src2[threadIdx.y][threadIdx.x] = src2[globalIdx]; // Moved write after read
}
