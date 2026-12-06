// task: Catmull-Rom 1D interpolation with alpha parameter (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* output - Output array for interpolated values
//         float* input  - Input array of control points
//         int    n       - Number of control points
//         float  alpha   - Interpolation parameter (0 <= alpha <= 1)
// bounds: n >= 2
// launch: (n+1) threads, 1 block

__device__ float interpolate_catmull_rom(float x, float y0, float y1, float y2, float y3, float alpha) {
    float a = -alpha * y0 + (1 + 2 * alpha) * y1 - (1 - alpha) * y2 + alpha * y3;
    float b = 2 * alpha * y0 - (5 + 4 * alpha) * y1 + (2 + 3 * alpha) * y2 - alpha * y3;
    float c = -alpha * y0 + alpha * y2;
    float d = y1;
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int n, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n + 1) {
        int i = max(0, min(idx - 1, n - 2));
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[idx] = interpolate_catmull_rom(static_cast<float>(idx) / (n - 1), input[i], input[i + 1], input[i + 2], input[min(i + 3, n - 1)], alpha);
    }
}
