// task: Calculate the average density of vehicles in a specific area (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   densities: float* - array of vehicle densities per cell
// bounds: nCells: int - number of cells, non-negative
// launch: 1D grid, 1D block with up to 512 threads

__device__ float sum(float* arr, int size) {
    float localSum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        localSum += arr[i];
    }
    return localSum;
}

extern "C" __global__ void kernel_entry(float* densities, float* avgDensity, int nCells) {
    const long long cellIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (cellIdx >= nCells) {
        return;
    }

    // Initialize shared memory
    __shared__ float sharedSum[512];
    sharedSum[threadIdx.x] = densities[cellIdx];
    // Removed syncthreads here

    // Reduce sum within the block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sharedSum[threadIdx.x] += sharedSum[threadIdx.x + stride];
        }
    }

    __syncthreads(); // Added syncthreads here

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(avgDensity, sharedSum[0]);
    }
}

extern "C" void finalize(float* avgDensity, int nCells, float* result) {
    *result = *avgDensity / static_cast<float>(nCells);
}
