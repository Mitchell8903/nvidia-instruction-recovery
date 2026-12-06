// task: Find nearest 3D site using a K-D tree on GPU (float, tree traversal).
// injection_type: safe

#include <cuda_runtime.h>

// args:   sites - array of 3D coordinates; query - query point; indices - output indices of nearest points; dists - output distances
// bounds: sites is at least 16 elements, query is a single 3D coordinate
// launch: grid stride loop with block size ( blockDim.x * blockDim.y * blockDim.z )
extern "C" __global__ void kernel_entry(float* sites, float* query, int* indices, float* dists) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_points = 16; // Fixed size for simplicity
    float min_dist = INFINITY;
    int min_index = -1;

    if (index < num_points) {
        float dx = query[0] - sites[index * 3];
        float dy = query[1] - sites[index * 3 + 1];
        float dz = query[2] - sites[index * 3 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < min_dist) {
            min_dist = dist;
            min_index = index;
        }
    }

    __shared__ float shared_dists[16];
    __shared__ int shared_indices[16];

    shared_dists[threadIdx.x] = min_dist;
    shared_indices[threadIdx.x] = min_index;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_dists[threadIdx.x] > shared_dists[threadIdx.x + s]) {
                shared_dists[threadIdx.x] = shared_dists[threadIdx.x + s];
                shared_indices[threadIdx.x] = shared_indices[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        dists[blockIdx.x * blockDim.x] = shared_dists[0];
        indices[blockIdx.x * blockDim.x] = shared_indices[0];
    }
}
