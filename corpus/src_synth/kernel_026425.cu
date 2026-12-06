// task: Calculate 4D integral with Antithetic Variates for `f(x) = exp(-sum(x_i^2)/sigma^2)`, Threefry4x32_10 RNG, per-thread state, and warp-level double reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[4]: input 4D vector, sigma: scalar sigma for the exponential function, out: output array
// bounds: x must be of size 4, sigma > 0, out must have enough space for grid.x * grid.y * grid.z * blockDim.x * blockDim.y * blockDim.z elements
// launch: 1D grid, 1D block

__device__ float threefry4x32_10(unsigned int s[4]) {
    unsigned int a = s[0];
    unsigned int b = s[1];
    unsigned int c = s[2];
    unsigned int d = s[3];

    for (int i = 0; i < 10; ++i) {
        a += b;
        b = (b << 7) | (b >> 25);
        b *= 1664525u;
        c += d;
        d = (d << 9) | (d >> 23);
        d *= 1013904223u;
        a += c;
        c = (c << 11) | (c >> 21);
        c *= 4294957665u;
    }

    s[0] = a; s[1] = b; s[2] = c; s[3] = d;
    return __int_as_float((long long)a * (long long)b * (long long)c * (long long)d);
}

__device__ float f(float* x, float sigma) {
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum += x[i] * x[i];
    }
    return exp(-sum / (sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* x, float sigma, float* out) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= gridDim.x * blockDim.x) return;

    unsigned int state[4] = {gid, 0, 0, 0};
    float result = f(x + 4 * gid, sigma);

    __shared__ float sdata[32];
    sdata[tid] = result;
    // Inserting barrier divergence
    if (tid < 16) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) out[gid] = sdata[0];
}
