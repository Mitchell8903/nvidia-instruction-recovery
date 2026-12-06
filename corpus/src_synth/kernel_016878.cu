// task: Update 2D Lenia next state for `float` cells, with a custom non-linear transfer function.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float custom_activation(float value) {
    return tanh(value * value);
}

extern "C" __global__ void kernel_entry(float* in, float* out, const float* w, int x, int y, float threshold) {
    long long idx = blockIdx.y * blockDim.y * gridDim.x * blockDim.x + 
                    blockIdx.x * blockDim.x + 
                    threadIdx.y * blockDim.x + 
                    threadIdx.x;
    
    if (idx >= x * y) return;

    int ix = idx % x;
    int iy = idx / x;

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            long long neighbor_idx = ix + dx + (iy + dy) * x;
            if (neighbor_idx >= 0 && neighbor_idx < x * y) {
                sum += in[neighbor_idx] * w[(dx + 1) * 3 + (dy + 1)];
            }
        }
    }

    float next_state = custom_activation(sum);
    out[idx] = next_state > threshold ? next_state : 0.0f;
}
