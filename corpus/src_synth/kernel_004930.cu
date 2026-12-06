// task: K-D tree search for points within a radius for `float3`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input array of points to search
// bounds: points is a pointer to float3 array, numPoints is positive
// launch: grid-stride loop with 1D block and grid

extern "C" __global__ void kernel_entry(float3* points, int numPoints, float radius, float3 queryPoint) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) return;

    float dx = points[idx].x - queryPoint.x;
    float dy = points[idx].y - queryPoint.y;
    float dz = points[idx].z - queryPoint.z;
    
    float distanceSquared = dx * dx + dy * dy + dz * dz;

    if (distanceSquared <= radius * radius) {
        // Output or mark the point as within radius
        atomicAdd((int*)points, 1); // Vulnerable WAW data race introduced here
    }
}
