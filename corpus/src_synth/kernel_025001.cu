// task: DBSCAN: Mark core points for `double` data
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   eps: double - epsilon radius for neighborhood
//         minPts: int - minimum number of points in neighborhood to consider a point as a core point
// bounds: grid size is the total number of points, block size can vary but should be small enough for quick synchronization
// launch: gridDim.x = ceil(total_points / blockDim.x), blockDim.x is chosen based on GPU properties

__device__ int count_neighbors(double* data, double eps, long long idx, int total_points) {
    int count = 0;
    for (long long j = 0; j < total_points; ++j) {
        if (idx != j && fabs(data[idx] - data[j]) < eps) {
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(double* data, double eps, int minPts, char* labels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ char shared_labels[128];
    if (threadIdx.x < 128) {
        shared_labels[threadIdx.x] = labels[idx];
    }
    __syncthreads();

    int neighbors_count = count_neighbors(data, eps, idx, gridDim.x * blockDim.x);
    if (neighbors_count >= minPts) {
        shared_labels[threadIdx.x] = 1; // Mark as core point
    } else {
        shared_labels[threadIdx.x] = -1; // Mark as noise
    }
    __syncthreads();

    labels[idx] = shared_labels[0]; // Write to the same address without coordination
}
