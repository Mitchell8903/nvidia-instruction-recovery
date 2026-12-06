// task: Muller's method for complex float, finding roots in a specific quadrant
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 (float), y0 (float), z0 (float), w0 (float), x1 (float), y1 (float), z1 (float), w1 (float), x2 (float), y2 (float), z2 (float), w2 (float), tolerance (float)
// bounds: none
// launch: grid-stride loop over all 4 arguments, each block processes one set of 4 complex numbers

__device__ float muller(float a0, float b0, float c0, float d0, float a1, float b1, float c1, float d1, float a2, float b2, float c2, float d2, float tolerance) {
    const int MAX_ITER = 100;
    float x0 = 0.0f;
    for (int i = 0; i < MAX_ITER; ++i) {
        float f0 = a0 * x0 * x0 + b0 * x0 + c0 + d0;
        float f1 = a1 * x0 * x0 + b1 * x0 + c1 + d1;
        float f2 = a2 * x0 * x0 + b2 * x0 + c2 + d2;
        if (fabsf(f0) < tolerance || fabsf(f1) < tolerance || fabsf(f2) < tolerance) {
            break;
        }
        float h0 = x0 - f0 / ((a0 * x0 + b0) * 2.0f);
        float h1 = h0 - (f1 - f0) / ((a1 * h0 + b1) * 2.0f);
        float h2 = h1 - (f2 - f1) / ((a2 * h1 + b2) * 2.0f);
        if (fabsf(h2) < tolerance) {
            break;
        }
        x0 -= h2;
    }
    return x0;
}

extern "C" __global__ void kernel_entry(float* results, float x0, float y0, float z0, float w0, float x1, float y1, float z1, float w1, float x2, float y2, float z2, float w2, float tolerance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) {
        float result = muller(x0, y0, z0, w0, x1, y1, z1, w1, x2, y2, z2, w2, tolerance);
        results[idx + 1] = result; // Out-of-bounds write: Writing to results[4]
    }
}
