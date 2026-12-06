// task: Compute local image variance (float, 5x5 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, float* - bounds: none launch: grid stride
extern "C" __global__ void kernel_entry(float* in) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 5 || y >= 5) return;

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const int idx = (y + j) * 5 + (x + i);
            if (idx >= 0 && idx < 25) {
                sum += in[idx];
            }
        }
    }

    float mean = sum / 25.0f;
    float variance = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const int idx = (y + j) * 5 + (x + i);
            if (idx >= 0 && idx < 25) {
                variance += (in[idx] - mean) * (in[idx] - mean);
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    in[y * 5 + x] = variance;
}
