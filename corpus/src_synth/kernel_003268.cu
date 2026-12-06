// task: Resolve closest hit from multiple intersections for a ray (float, warp-level reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rayOrigin (3 floats), rayDirection (3 floats), hitPoints (pointer to array of 3 floats), numHits (int)
// bounds: hitPoints points to a valid array with at least numHits elements, numHits > 0
// launch: grid stride loop, one thread per intersection

extern "C" __global__ void kernel_entry(float* rayOrigin, float* rayDirection, float* hitPoints, int numHits) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numHits) return;

    float* hitPoint = hitPoints + index * 3;
    float distanceSquared = 0.0f;
    for (int i = 0; i < 4; ++i) { // Change loop upper-bound to one past the end
        float diff = hitPoint[i] - rayOrigin[i];
        distanceSquared += diff * diff;
    }

    // Store the squared distance and point index in shared memory
    extern __shared__ float sharedMemory[];
    int sindex = threadIdx.x * 2;
    sharedMemory[sindex] = distanceSquared;
    sharedMemory[sindex + 1] = static_cast<float>(index);
    __syncthreads();

    // Warp-level reduction to find the minimum squared distance and its index
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            float currentDist = sharedMemory[sindex];
            int currentIndex = static_cast<int>(sharedMemory[sindex + 1]);
            float otherDist = sharedMemory[sindex + 2 * offset];
            int otherIndex = static_cast<int>(sharedMemory[sindex + 1 + 2 * offset]);

            if (otherDist < currentDist) {
                sharedMemory[sindex] = otherDist;
                sharedMemory[sindex + 1] = otherIndex;
            }
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        float minDistanceSquared = sharedMemory[0];
        int minIndex = static_cast<int>(sharedMemory[1]);
        hitPoints[minIndex * 3] = rayOrigin[0] + rayDirection[0] * sqrt(minDistanceSquared);
        hitPoints[minIndex * 3 + 1] = rayOrigin[1] + rayDirection[1] * sqrt(minDistanceSquared);
        hitPoints[minIndex * 3 + 2] = rayOrigin[2] + rayDirection[2] * sqrt(minDistanceSquared);
    }
}
