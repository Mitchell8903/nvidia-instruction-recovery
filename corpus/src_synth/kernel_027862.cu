// task: Recursive 2nd order IIR high-pass filter (double, out-of-place, biquad)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, double* a0, double* a1, double* a2, double* b1, double* b2, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    __shared__ double s[3];
    if (threadIdx.x == 0) {
        s[0] = 0.0; // z1
        s[1] = 0.0; // z2
    }
    __syncthreads();

    double x = input[idx];
    double y = a0[0] * x + a1[0] * s[0] - a2[0] * s[1];
    output[idx] = b1[0] * s[0] - b2[0] * s[1];

    if (threadIdx.x < 2) { // Injected divergence
        s[1] = s[0];
        s[0] = x;
    }

    __syncthreads();
}
