// task: Evaluate a smoothed kernel function for SPH (float, cubic spline, `W(|r|,h)`)
// injection_type: raw_data_race

// args:   float *r - particle positions, float *h - smoothing lengths, float *w - output weights, int n - number of particles
// bounds: n > 0
// launch: (n + blockDim.x - 1) / blockDim.x

#include <cuda_runtime.h>

__device__ float W(float r, float h) {
    if (r >= h)
        return 0.0f;
    else {
        float x = r / h;
        return 315.0f * pow(1 - x * x, 3);
    }
}

extern "C" __global__ void kernel_entry(float *r, float *h, float *w, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    float r_value = r[idx];
    float h_value = h[idx];

    w[idx] = W(r_value, h_value);
}
