// task: Filter points that are too close to the sensor (float3, discard points with small Z)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: array of float3 points, numPoints: number of points, minZ: minimum allowable Z value
// bounds: numPoints > 0, minZ >= 0
// launch: grid-stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float3* points, int numPoints, float minZ) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < numPoints) {
        // Remove __syncthreads() to introduce race
        float z = points[index].z;
        if (z >= minZ) {
            // Keep point
        } else {
            // Discard point by setting it to a special value
            points[index] = make_float3(-1.0f, -1.0f, -1.0f);
        }
    }
}
