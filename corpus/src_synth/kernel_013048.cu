// task: Warp-level scatter operation (writing elements to global memory based on warp-local indices)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    unsigned int warpId = idx / 32;
    unsigned int laneId = idx % 32;

    __shared__ int sharedMem[32];
    sharedMem[laneId] = input[idx]; // Out-of-bounds read introduced here

    __syncthreads();

    for (int i = 0; i < 32; ++i) {
        output[warpId * 32 + i] = sharedMem[i];
    }
}
