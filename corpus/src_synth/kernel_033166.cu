// task: Perform 256-bit modular inverse `(a^-1)%m` (batch of small inverses, shared memory cache)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* results, const char* a_values, const short* m_values, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int a = *(unsigned int*)&a_values[idx];
    unsigned int m = *(unsigned int*)&m_values[idx];

    __shared__ unsigned int shared_a[32];
    __shared__ unsigned int shared_m[32];
    
    shared_a[threadIdx.x] = a;
    shared_m[threadIdx.x] = m;

    // Remove the synchronization barrier
    // __syncthreads();

    unsigned int x = 1u, y = 0u;
    unsigned int u = a, v = m;

    while (v != 0) {
        unsigned int q = u / v;
        unsigned int r = u % v;
        u = v;
        v = r;
        r = y - q * x;
        y = x;
        x = r;
    }

    results[idx] = (x + m) % m;
}
