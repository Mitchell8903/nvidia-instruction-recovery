// task: Deduplicate int32 array using cooperative groups for a grid-wide hash set.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, char* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;
    const int gdimx = gridDim.x;

    __shared__ int shmem[256];
    if (tid < 256) {
        shmem[tid] = input[bid * bdimx + tid];
    }

    for (int i = 1; i < 256; ++i) {
        shmem[tid] -= shmem[tid - i];
        __syncthreads();
    }

    if (tid == 0 && shmem[0] != 0) {
        output[bid] = 1;
    } else {
        output[bid] = 0;
    }
}
