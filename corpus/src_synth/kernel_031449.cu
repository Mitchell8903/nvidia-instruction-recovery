// task: Zero out a block of shared memory (int, using __syncwarp() for efficiency)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   size - number of elements to zero out in shared memory
// bounds: size must be non-negative and <= 512
// launch: grid-stride loop, block size up to 512

__device__ void zeroSharedMemory(int* sharedMem, int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sharedMem[i] = threadIdx.x; // Plain non-atomic write instead of atomicAdd
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* sharedMem, int size) {
    zeroSharedMemory(sharedMem, size);
}
