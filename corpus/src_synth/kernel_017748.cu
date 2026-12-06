// task: Generate random samples in a 2D bounding box (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   min_x, min_y, max_x, max_y - bounds of the bounding box
// bounds: min_x < max_x, min_y < max_y, grid dimensions match block dimensions
// launch: grid size and block size must be equal for each dimension
extern "C" __global__ void kernel_entry(float *out, float min_x, float min_y, float max_x, float max_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * blockDim.y) return;

    if (threadIdx.x < blockDim.x / 2) __syncthreads();

    out[idx] = min_x + (max_x - min_x) * __sinf(idx);
}
