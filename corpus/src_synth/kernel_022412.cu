// task: Find best ant's path from current iteration's paths using shared memory reduction (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   paths - float* to array of paths, numPaths - int, pathLength - int
// bounds: numPaths > 0, pathLength > 0
// launch: grid stride loop over numPaths with block size equal to or greater than numPaths

__device__ float reduceSharedMemory(float* shared, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* paths, int numPaths, int pathLength) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid >= numPaths) {
        return;
    }

    extern __shared__ float sharedMemory[];
    sharedMemory[tid] = paths[pid];

    float result = reduceSharedMemory(sharedMemory, tid);
    // WAW data race: multiple threads write to the same address without coordination
    paths[blockIdx.x] = result; // Remove if (tid == 0) guard
}
