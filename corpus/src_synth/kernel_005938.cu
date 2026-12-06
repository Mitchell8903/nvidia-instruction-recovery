// task: Batched scalar multiplication (kP) on Montgomery curve (X-coordinate only ladder).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* out, const char* in, const float* k, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float K = k[idx];
    const char* p_in = &in[idx * 32];

    __shared__ char s_p[32];
    int tid = threadIdx.x;
    for (int i = 0; i < 32; ++i) {
        s_p[i] = p_in[i];
    }
    __syncthreads();

    char* p_out = &out[idx * 32];
    for (int j = 0; j < 32; ++j) {
        p_out[j + 1] = static_cast<char>(s_p[j] * K); // Out-of-bounds write
    }
}
