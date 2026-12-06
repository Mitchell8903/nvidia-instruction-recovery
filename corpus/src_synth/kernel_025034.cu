// task: DBSCAN: Perform range query for points in a block of shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input array of points
// bounds: points is always non-empty and size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be equal to the number of points

__device__ float distance(float3 p1, float3 p2) {
    return sqrtf(powf(p1.x - p2.x, 2) + powf(p1.y - p2.y, 2) + powf(p1.z - p2.z, 2));
}

extern "C" __global__ void kernel_entry(float3* points, int radius, int* labels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float3 point = points[idx];

    labels[idx] = -1; // Initialize label to noise

    for (int i = 0; i < blockDim.x; ++i) {
        if (idx != i) {
            float d = distance(point, points[i]);
            if (d <= radius) {
                __syncthreads(); // Ensure all threads have updated labels before checking others
                labels[idx] = 0; // Point is within range
                break;
            }
        }
    }

    if (labels[idx] == -1) {
        labels[idx] = idx + 1; // Assign point to its own cluster
    }
}
