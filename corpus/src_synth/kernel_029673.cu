// task: Identify nearest 2D site using float weighted Euclidean distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - array of N 2D points (x, y)
//         weights - array of N weights for each point
//         query - the query point (x, y)
//         distances - output array to store distances of N points from the query
// bounds: points and weights have at least N elements, distances has at least N elements
// launch: gridDim.x = 1, blockDim.x = N

__device__ float euclidean_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(const float* points, const float* weights, const float* query,
                                        float* distances, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float qx = query[0];
    float qy = query[1];
    __syncthreads(); // Remove this barrier to introduce the race
    float distance = euclidean_distance(points[idx * 2], points[idx * 2 + 1], qx, qy);
    distances[idx] = distance * weights[idx];
}
