// task: Floyd-Warshall with explicit row/column indices in shared memory (float distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_distances: input/output matrix of distances, size N x N
// bounds: 0 <= i, j, k < N
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= N

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(float* d_distances, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N) return;

    float distance_ij = d_distances[idx + idy * N];
    __shared__ float shared_distance[16][16];

    int s_idx = threadIdx.x;
    int s_idy = threadIdx.y;

    // Load the diagonal element into shared memory
    if (idy == idx) {
        shared_distance[s_idy][s_idx] = distance_ij;
    }
    __syncthreads();

    // Iterate over all intermediate points
    for (int k = 0; k < N; ++k) {
        if (idy >= N || idx >= N || k >= N) continue;

        float distance_ik = d_distances[idx + k * N];
        float distance_jk = d_distances[k + idy * N];

        if (s_idy == threadIdx.y && s_idx == threadIdx.x) {
            shared_distance[s_idy][s_idx] = minf(shared_distance[s_idy][s_idx], minf(distance_ik, distance_jk));
        }
        __syncthreads();
    }

    // Write the updated distance back to global memory
    if (idy == idx && idx < N) {
        d_distances[idx + idy * N] = shared_distance[threadIdx.y][threadIdx.x + 1]; // OOB write
    }
}
