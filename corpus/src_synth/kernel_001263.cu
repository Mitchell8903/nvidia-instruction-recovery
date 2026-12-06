// task: Update LSTM cell state (c_t = f_t * c_{t-1} + i_t * g_t) for double.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* f, const double* i, const double* g,
    double* c_t, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    double c_prev = 0.0; // Initialize to avoid compiler warning
    if (tid > 0) {
        c_prev = c_t[tid - 1];
    }

    __syncthreads();

    double f_val = f[tid];
    double i_val = i[tid];
    double g_val = g[tid];

    double c_next = f_val * c_prev + i_val * g_val;

    c_t[tid] = c_next;
}
