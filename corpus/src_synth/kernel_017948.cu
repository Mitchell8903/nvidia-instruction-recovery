// task: Evaluate path points for proximity to other agents (float, k-d tree).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* points - input array of point coordinates [x0, y0, z0, x1, y1, z1, ...]
// bounds: points is a valid pointer to an array of at least n*3 floats, where n is the number of points
// launch: gridDim.x * blockDim.x should be greater than or equal to n

__device__ float euclidean_distance(float3 point1, float3 point2) {
    return sqrtf((point1.x - point2.x) * (point1.x - point2.x) +
                 (point1.y - point2.y) * (point1.y - point2.y) +
                 (point1.z - point2.z) * (point1.z - point2.z));
}

extern "C" __global__ void kernel_entry(float* points, int n, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 current_point = {points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]};
    bool is_proximate = false;

    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;
        float3 other_point = {points[i * 3], points[i * 3 + 1], points[i * 3 + 2]};
        float dist = euclidean_distance(current_point, other_point);
        if (dist < threshold) {
            is_proximate = true; // Removed the atomicAdd
            break;
        }
    }

    // Assuming there's a shared memory array to store results
    extern __shared__ bool proximity_flags[];
    proximity_flags[threadIdx.x] = is_proximate;

    __syncthreads();

    // Reduce the proximity flags to one value if needed
    int tid = threadIdx.x;
    while (tid > 0) {
        if (tid >= blockDim.x / 2) return; // Only one thread should execute below
        if (proximity_flags[tid] && proximity_flags[tid + tid]) {
            proximity_flags[tid] = true;
        }
        __syncthreads();
        tid >>= 1;
    }

    // Assuming there's a global memory array to store results
    points[idx * 3 + n] = proximity_flags[0];
}
