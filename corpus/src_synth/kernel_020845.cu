// task: Warp-level __syncwarp() for memory consistency
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void warp_sync() {
    __syncwarp();
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= width) return;

    // Perform some computation using warp_sync for memory consistency
    char value = input[gid];
    __syncthreads(); // Ensure all reads are completed

    output[gid] = value + tid; // Remove the atomic write and remove the if guard
}
