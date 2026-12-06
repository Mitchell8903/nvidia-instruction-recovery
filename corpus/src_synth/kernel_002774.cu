// task: Compute depth buffer from closest hit distances (float hit_dist, float near_plane, float far_plane).
// injection_type: divergent_thread

// args:   hit_dist: pointer to array of hit distances, near_plane: plane distance, far_plane: plane distance
// bounds: None
// launch: Grid stride loop; each block processes a portion of the input

#include <cuda_runtime.h>

__device__ float map_to_depth(float dist, float near, float far) {
    return (far - near) / dist + near;
}

extern "C" __global__ void kernel_entry(float* hit_dist, float near_plane, float far_plane, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        float depth = map_to_depth(hit_dist[idx], near_plane, far_plane);
        hit_dist[idx] = depth;
    }
}
