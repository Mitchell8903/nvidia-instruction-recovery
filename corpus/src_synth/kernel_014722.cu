// task: Generate uniform double numbers (Xoroshiro128+) using L2 cache hints for output buffer.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *output, int num_elements) {
    unsigned long long s[2] = {0, 1}; // Seed values

    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= num_elements * 2) return;

    __shared__ double s_shared[32];

    s_shared[threadIdx.x] = s[0];
    s_shared[threadIdx.x + 16] = s[1];
    __syncthreads();

    unsigned long long a = s_shared[threadIdx.x];
    unsigned long long b = s_shared[threadIdx.x + 16];
    for (int i = 0; i < 24; ++i) {
        unsigned long long t = a * 5;
        a = b ^ (t >> 7);
        b = t ^ ((b << 9) | (a >> 48));
    }
    s_shared[threadIdx.x] = a;
    s_shared[threadIdx.x + 16] = b;

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    output[idx] = double(a) * 0.23283064365386963e-17; // 1 / UINT64_MAX
    if (idx + 1 < num_elements * 2) {
        output[idx + 1] = double(b) * 0.23283064365386963e-17;
    }
}
