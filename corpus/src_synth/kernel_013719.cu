// task: SPECT depth-dependent resolution compensation, float
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input data in float format, 3D array
// bounds: input dimensions (W, H, D)
// launch: gridDim.x == W, blockDim.x == H * D, shared memory: none

extern "C" __global__ void kernel_entry(float* input, int width, int height, int depth) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx >= width) return;

    int w = static_cast<int>(idx);
    for (int h = 0; h < height; ++h) {
        for (int d = 0; d < depth; ++d) {
            int offset = (w * height + h) * depth + d;
            // Apply depth-dependent resolution compensation here
            input[offset] *= 1.0 / (d + 1);  // Example operation: simple scaling based on depth
        }
    }
}
