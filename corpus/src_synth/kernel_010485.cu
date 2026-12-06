// task: MC path generation, storing path sums for Asian options in shared memory.
// injection_type: safe

// args:   paths: pointer to input data, steps: number of steps per path, numPaths: total number of paths
// bounds: 0 <= i < numPaths, 0 <= j < steps
// launch: grid size must be at least (numPaths + blockDim.x - 1) / blockDim.x, block size must divide evenly into steps

#include <cuda_runtime.h>

__device__ float calculatePathSum(float* paths, int step, int pathIndex) {
    return paths[pathIndex * step] + calculatePathSum(paths, step + 1, pathIndex);
}

extern "C" __global__ void kernel_entry(float* paths, float* sums, int steps, int numPaths) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numPaths) return;

    extern __shared__ float sharedSums[];

    // Initialize shared memory
    int sharedIndex = threadIdx.x;
    if (sharedIndex < steps) {
        sharedSums[sharedIndex] = 0.0f;
    }
    __syncthreads();

    for (int j = 0; j < steps; ++j) {
        if (j + threadIdx.x < steps) {
            sharedSums[threadIdx.x] += calculatePathSum(paths, j, globalIdx);
        }
        __syncthreads();
        // Reduce to compute the sum of all elements in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sharedSums[threadIdx.x] += sharedSums[threadIdx.x + s];
            }
            __syncthreads();
        }
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        sums[globalIdx] = sharedSums[0];
    }
}
