// task: Batched random walk generation (int paths)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   paths [output array of random walks], nPaths [number of paths], steps [number of steps per path], seed [initial random seed]
// bounds: paths must be allocated and large enough to hold nPaths * steps elements; seed is a non-negative integer
// launch: grid size (nPaths / blockDim.x, 1); block size (blockDim.x, 1)

__device__ float nextFloat(float prev) {
    return fmod(prev * 12345.6789f + 0.12345f, 1.0f);
}

extern "C" __global__ void kernel_entry(int* paths, int nPaths, int steps, float seed) {
    const long long pathId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pathId >= nPaths) return;

    long long index = pathId;
    float randState = seed + pathId * 12345.6789f;

    for (int i = 0; i < steps; ++i) {
        randState = nextFloat(randState);
        paths[index] = __float2int_rn(randState * 100.0f); // Removed __syncthreads() here
        index += nPaths;
    }
}
