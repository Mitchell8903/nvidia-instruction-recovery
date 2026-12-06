// task: Merge depth and normal AOV contributions using warp shuffle (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_depth_out: output array for depth
//         d_normal_out: output array for normals
//         d_depth_in: input array for depth
//         d_normal_in: input array for normals
// bounds: Each thread processes one element from the input arrays
// launch: 1D grid with at least as many threads as elements in the input arrays

__device__ float shuffle_add(float var, unsigned int width) {
    return __shfl_sync(0xFFFFFFFF, var, width);
}

extern "C" __global__ void kernel_entry(
    float* d_depth_out,
    float* d_normal_out,
    const float* d_depth_in,
    const float* d_normal_in
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) { // Divergent barrier
            __syncthreads();
        }
        float depth = shuffle_add(d_depth_in[idx], blockDim.x);
        float normal = shuffle_add(d_normal_in[idx], blockDim.x);

        d_depth_out[idx] = depth;
        d_normal_out[idx] = normal;
    }
}
