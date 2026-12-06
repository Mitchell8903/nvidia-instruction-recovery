// task: General: Compute nearest neighbor for each float point in a dataset
// injection_type: waw_data_race

#include <cuda_runtime.h>
// args:   dataset: input array of points, query: point to find nearest neighbors for, k: number of neighbors to return, resultIndices: output array for indices of nearest neighbors
// bounds: dataset must be non-empty, query and resultIndices must have enough space for the results
// launch: grid size should match the number of data points, block size should be chosen based on memory access patterns

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf(powf(x2 - x1, 2.0f) + powf(y2 - y1, 2.0f) + powf(z2 - z1, 2.0f));
}

extern "C" __global__ void kernel_entry(float* dataset, float queryX, float queryY, float queryZ, int k, int* resultIndices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long minDistIdx = -1;
    float minDist = INFINITY;

    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i == idx) continue; // Skip self comparison

        float dist = distance(dataset[i*3], dataset[i*3+1], dataset[i*3+2], queryX, queryY, queryZ);
        if (dist < minDist) {
            minDist = dist;
            minDistIdx = i;
        }
    }

    // Ensure all threads have computed their nearest neighbor before writing to shared memory
    __syncthreads();

    // Write the nearest neighbor index to global memory without atomicity
    resultIndices[idx] = minDistIdx;  // Vulnerability: no atomic write
}
