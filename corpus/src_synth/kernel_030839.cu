// task: Spatial impulse response generation for virtual acoustics (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size: number of points in the grid
// bounds: grid_size is positive
// launch: any
extern "C" __global__ void kernel_entry(const float* input, const float* impulse, float* output, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        long long src_idx = idx + i;
        if (src_idx < 0 || src_idx >= grid_size) continue;
        result += input[src_idx] * impulse[i + 1]; // Remove the check here
    }
    output[idx] = result;
}
