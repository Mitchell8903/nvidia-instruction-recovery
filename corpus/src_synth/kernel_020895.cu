// task: Global Average Pooling backward pass
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void safe_add(float& a, float b) {
    a += b;  // Injected non-atomic write instead of atomicAdd
}

extern "C" __global__ void kernel_entry(const float* d_output, float* d_input_grad, int n, int h, int w) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (channel >= n) {
        return;
    }

    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            int input_idx = channel * h * w + row * w + col;
            safe_add(d_input_grad[input_idx], d_output[channel]);  // Removed the conditional guard
        }
    }
}
