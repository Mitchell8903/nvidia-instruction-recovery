// task: K-D tree nearest neighbor search for `float4` points
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_points: float4* - pointer to the array of input points, n: int - number of points, query_point: float4 - point to find nearest neighbor for, output_index: int* - pointer to store index of nearest neighbor
// bounds: 0 <= i < n
// launch: grid stride loop, block size should be a multiple of 32

__device__ float distance(float4 p1, float4 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    float dz = p1.z - p2.z;
    float dw = p1.w - p2.w;
    return dx * dx + dy * dy + dz * dz + dw * dw;
}

extern "C" __global__ void kernel_entry(float4* input_points, int n, float4 query_point, int* output_index) {
    extern __shared__ float shared_distances[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float min_distance = distance(input_points[idx], query_point);
    shared_distances[threadIdx.x] = min_distance;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_distances[threadIdx.x] > shared_distances[threadIdx.x + s]) {
                shared_distances[threadIdx.x] = shared_distances[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    int min_index;
    if (threadIdx.x == 0) {
        min_distance = shared_distances[0];
        min_index = idx;
        for (long long i = 1; i < blockDim.x; ++i) {
            float dist = shared_distances[i];
            if (dist < min_distance) {
                min_distance = dist;
                min_index = idx + i;
            }
        }
        output_index[blockIdx.x] = min_index;
    } else if (threadIdx.x == 1) { // Introduce barrier divergence
        __syncthreads(); // Some threads will wait here while others continue
    }
}
