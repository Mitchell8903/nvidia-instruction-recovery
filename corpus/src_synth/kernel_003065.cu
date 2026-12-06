// task: Prepare texture coordinates for sampling (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_coords - input texture coordinates (2D float)
// bounds: 0 <= x, y < 1.0
// launch: grid-stride loop; blocks must be 1x1

extern "C" __global__ void kernel_entry(float* out_coords, const float* in_coords, int num_coords) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_coords) return;

    // Ensure bounds are respected
    float x = max(0.0f, min(in_coords[idx * 2], 1.0f));
    float y = max(0.0f, min(in_coords[idx * 2 + 1], 1.0f));

    out_coords[idx * 2] = x;
    out_coords[idx * 2 + 1] = y;

    __syncthreads();
}
