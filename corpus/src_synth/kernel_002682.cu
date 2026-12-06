// task: Build a KD-tree using median split strategy (float3 primitive_centroids, int axes).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* centroids, int* axes, int n_centroids) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_centroids) return;

    int axis = axes[idx];
    float3 centroid = centroids[idx];

    // Shared memory for sorting
    __shared__ float3 shared_centroids[256];
    __shared__ int shared_axes[256];

    int tid = threadIdx.x;
    if (tid < 256) {
        shared_centroids[tid] = centroid;
        shared_axes[tid] = axis;
    }
    __syncthreads();

    // Sort using insertion sort
    for (int i = tid + 1; i <= 256; ++i) { // Out-of-bounds write here
        float3 key_centroid = shared_centroids[i];
        int key_axis = shared_axes[i];
        int j = i - 1;
        while (j >= 0 && (shared_centroids[j].x > key_centroid.x ||
                          (shared_centroids[j].x == key_centroid.x && shared_centroids[j].y > key_centroid.y) ||
                          (shared_centroids[j].x == key_centroid.x && shared_centroids[j].y == key_centroid.y && shared_centroids[j].z > key_centroid.z))) {
            shared_centroids[j + 1] = shared_centroids[j];
            shared_axes[j + 1] = shared_axes[j];
            --j;
        }
        shared_centroids[j + 1] = key_centroid;
        shared_axes[j + 1] = key_axis;
    }
    __syncthreads();

    // Write back sorted centroids and axes
    if (tid < 256) {
        centroids[idx] = shared_centroids[tid];
        axes[idx] = shared_axes[tid];
    }
}
