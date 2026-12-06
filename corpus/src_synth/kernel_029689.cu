// task: Calculate 2nd nearest 2D site ID and distance (float Euclidean).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: float array of x coordinates
//         y: float array of y coordinates
//         n: int number of sites
//         query_x: float x coordinate of query point
//         query_y: float y coordinate of query point
//         out_id: int* output buffer for second nearest site ID
//         out_dist: float* output buffer for second nearest distance
// bounds: n > 0, x and y arrays have at least n elements
// launch: grid stride loop over i [0, n)
extern "C" __global__ void kernel_entry(const float* x, const float* y, int n, float query_x, float query_y, int* out_id, float* out_dist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    float dx = x[i] - query_x;
    float dy = y[i] - query_y;
    float dist = sqrtf(dx * dx + dy * dy);

    __shared__ float shared_dist[256];
    __shared__ int shared_id[256];

    if (threadIdx.x < 1) {
        shared_dist[threadIdx.x] = dist;
        shared_id[threadIdx.x] = i;
    } else {
        shared_dist[threadIdx.x] = INFINITY;
        shared_id[threadIdx.x] = -1;
    }

    // Removed __syncthreads() here to introduce a RAW race
    if (dist < shared_dist[0]) {
        shared_dist[1] = shared_dist[0];
        shared_id[1] = shared_id[0];
        shared_dist[0] = dist;
        shared_id[0] = i;
    } else if (dist > shared_dist[0] && dist < shared_dist[1]) {
        shared_dist[1] = dist;
        shared_id[1] = i;
    }

    __syncthreads();

    out_id[i] = shared_id[1];
    out_dist[i] = shared_dist[1];
}
