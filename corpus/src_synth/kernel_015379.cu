// task: Interpolate `float` particle current from grid to particle positions.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in:  input float grid, out: output interpolated values, pos: particle positions, size: grid size
// bounds: pos are normalized [0,1] and within bounds of grid
// launch: 1D block with blockDim.x threads

extern "C" __global__ void kernel_entry(float* in, float* out, float2* pos, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float2 p = pos[idx];
    int x0 = floorf(p.x);
    int y0 = floorf(p.y);
    int x1 = min(x0 + 1, size - 1);
    int y1 = min(y0 + 1, size - 1);

    float tx = p.x - x0;
    float ty = p.y - y0;

    float q11 = in[y0 * size + x0];
    float q21 = in[y0 * size + x1];
    float q12 = in[y1 * size + x0];
    float q22 = in[y1 * size + x1];

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent barrier

    float interpolated = (1 - tx) * ((1 - ty) * q11 + ty * q12) + tx * ((1 - ty) * q21 + ty * q22);

    out[idx] = interpolated;
}
