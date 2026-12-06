// task: Copy int32 array from global to texture memory for read-only caching.
// injection_type: safe

#include <cuda_runtime.h>
#define TILE_WIDTH 16

__device__ __constant__ int32_t texData[TILE_WIDTH * TILE_WIDTH];

extern "C" __global__ void kernel_entry(int32_t* globalData, long long dataSize) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < dataSize) {
        texData[tid] = globalData[tid];
    }
    __syncthreads();
}
