// task: DBSCAN: Identify border points based on core neighbor and distance
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (float*): input data array; n (int): number of elements; eps (float): epsilon radius for neighborhood search; min_pts (int): minimum points to form a cluster; labels (int*): output labels array; border_flags (char*): output border flag array
// bounds: 0 <= i < n, 0 <= eps > 0.0, min_pts > 1
// launch: grid-stride loop with shared memory for efficient neighbor search

__device__ int find_neighbors(float *data, float eps, int idx, int n) {
    __shared__ float neighbors[256];
    int count = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (i != idx && data[i] - data[idx] <= eps && data[idx] - data[i] <= eps) {
            neighbors[count++] = data[i];
        }
    }
    // Removed __syncthreads()
    return count;
}

extern "C" __global__ void kernel_entry(float *data, int n, float eps, int min_pts, int *labels, char *border_flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int neighbor_count = find_neighbors(data, eps, idx, n);
    labels[idx] = neighbor_count < min_pts ? 0 : 1; // Core point
    border_flags[idx] = 0;

    __syncthreads();
}
