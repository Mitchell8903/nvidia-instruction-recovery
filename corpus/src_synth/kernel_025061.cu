// task: Hierarchical: Calculate number of points in each cluster after a merge
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points (input) - array of float coordinates
// bounds: points has at least numPoints elements
// launch: numBlocks * blockDim.x must be greater than or equal to numPoints

extern "C" __global__ void kernel_entry(float* points, int numPoints) {
    extern __shared__ float sharedPoints[];

    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numPoints) return;

    // Load data into shared memory
    sharedPoints[threadIdx.x] = points[globalIdx];
    // Removed the sync here to introduce WAR

    // Reduce to count the number of points in each cluster
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sharedPoints[threadIdx.x] += sharedPoints[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        points[globalIdx / blockDim.x] = sharedPoints[0];
    }
}
