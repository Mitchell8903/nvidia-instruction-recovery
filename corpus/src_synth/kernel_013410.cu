// task: Generate indices for a triangle fan from a grid (uint)
// injection_type: safe

#include <cuda_runtime.h>

// args:   width - width of the grid
// bounds: width > 0
// launch: gridDim.x * blockDim.x == width

extern "C" __global__ void kernel_entry(uint* output, uint width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width) {
        output[idx] = idx;
    }
}
