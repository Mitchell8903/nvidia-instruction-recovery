// task: Calculate the "time to travel" to next intersection (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float timeToNextIntersection [output], char* distances [input], int numIntersections [input]
// bounds: distances is a valid pointer with at least numIntersections elements, numIntersections > 0
// launch: grid-stride loop, numBlocks * blockDim.x >= numIntersections

__device__ float computeTimeToNextIntersection(float distance) {
    return distance / 1.2f; // Assuming speed of 1.2 units per second for simplicity
}

extern "C" __global__ void kernel_entry(float* timeToNextIntersection, const char* distances, int numIntersections) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(numIntersections)) return;

    float distance = static_cast<float>(distances[index]);
    // Inject WAW data race by removing the atomic guard
    timeToNextIntersection[index] = computeTimeToNextIntersection(distance); // Vulnerability here
}
