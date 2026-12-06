// task: Point cloud radius outlier removal (float, density-based, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to input point cloud data (Nx3 float)
// bounds: Nx3 float array with N > 0
// launch: N <= gridDim.x * blockDim.x

__device__ float euclideanDistance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* points, float radius, int* outliers) {
    extern __shared__ float sharedPoints[];

    const int idx = threadIdx.x;
    const int stride = blockDim.x;

    // Load data into shared memory
    for (int i = idx; i < 3 * gridDim.x * blockDim.x; i += stride) {
        if (i / 3 < gridDim.x * blockDim.x) {
            sharedPoints[i] = points[idx + i].x;
            sharedPoints[3 * blockDim.x + i] = points[idx + i].y;
            sharedPoints[6 * blockDim.x + i] = points[idx + i].z;
        }
    }

    // Remove the syncthreads here
    // __syncthreads();

    // Calculate density for the current point
    int count = 0;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (euclideanDistance(make_float3(sharedPoints[i], sharedPoints[3 * blockDim.x + i], sharedPoints[6 * blockDim.x + i]), 
                              make_float3(sharedPoints[idx], sharedPoints[3 * blockDim.x + idx], sharedPoints[6 * blockDim.x + idx])) <= radius) {
            ++count;
        }
    }

    // Mark outliers
    if (count < 2) {
        outliers[idx] = 1;
    } else {
        outliers[idx] = 0;
    }
}
