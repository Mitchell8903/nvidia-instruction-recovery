// task: Compute median split plane for KD-tree on triangle centroids (float3 centroids, int axis, float output_median_pos).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float get_centroid_value(const float3& centroid, int axis) {
    if (axis == 0) return centroid.x;
    else if (axis == 1) return centroid.y;
    else return centroid.z;
}

extern "C" __global__ void kernel_entry(float3* centroids, int axis, float* output_median_pos) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_centroids = gridDim.x * blockDim.x;

    __shared__ float shared_centroids[256];
    if (tid < num_centroids) {
        shared_centroids[threadIdx.x] = get_centroid_value(centroids[tid], axis);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_centroids[threadIdx.x] += shared_centroids[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *output_median_pos = shared_centroids[256]; // OOB read
    }
}
