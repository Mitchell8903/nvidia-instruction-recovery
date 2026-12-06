// task: Compute 2D Lenia next state for double cells with a 13x13 custom kernel and zero boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double custom_activation(double x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(double* in, double* out, const double* k, int w, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= w || idy >= h) return;

    long long i = idy * (w + 2) + idx;
    double sum = 0.0;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int ki = (ky + 1) * w + (kx + 1);
            sum += in[i + ky * (w + 2) + kx] * k[ki];
        }
    }

    out[i + 1] = custom_activation(sum); // Out-of-bounds write
}
