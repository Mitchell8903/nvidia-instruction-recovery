// task: Natural Neighbor Interpolation for 2D scattered data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   xq: query points (x,y)
// bounds: each dimension is at least 1 element long
// launch: grid-stride loop over all query points

extern "C" __global__ void kernel_entry(float *xq, float *yq, float *values, 
                                        float *result, int nx, int ny) {
    const int qx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (qx >= nx) return;

    float qx_val = 0.0f;
    float wsum = 0.0f;

    for (int xi = max(0, qx - 1); xi <= min(nx - 1, qx + 1); ++xi) {
        for (int yi = max(0, 0); yi <= min(ny - 1, 0); ++yi) {
            float dx = xq[qx] - values[yi * nx + xi];
            float dy = yq[qx] - values[(yi + 1) * nx + xi];
            float w = (dx * dx + dy * dy);
            if (w != 0.0f) {
                qx_val += values[(yi + 1) * nx + xi] / w;
                wsum += 1.0f / w;
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    result[qx] = (wsum > 0.0f) ? qx_val / wsum : 0.0f;
}
