// task: K-Means: Broadcast updated float centroids from global to shared memory for next iteration
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* centroids, const int* assignments, float* points, const int numPoints, const int numCentroids) {
    const int pointId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pointId >= numPoints) return;

    const int centroidId = assignments[pointId];

    extern __shared__ float s_centroids[];

    if (threadIdx.x < numCentroids) {
        s_centroids[threadIdx.x] = centroids[centroidId * numCentroids + threadIdx.x];
    }

    __syncthreads();

    // WAW data race: multiple threads write to the same memory address without coordination
    points[numPoints * centroidId + pointId] = s_centroids[pointId];  // Plain non-atomic write instead of atomicAdd
}
