// task: Generate a random 256-bit scalar for ECC using PCG (warp-level, `__shfl_sync`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int seed) {
    unsigned long long s0 = (unsigned long long)(seed * 123456789 + threadIdx.x);
    unsigned long long s1 = (unsigned long long)(s0 * 123456789 + blockDim.x);

    __shared__ unsigned int shmem[32];

    for (int i = 0; i < 8; ++i) {
        unsigned long long a = s0;
        unsigned long long b = s1;

        a *= 6364136223846793005ULL;
        b += 1442695040888963407ULL;
        s0 = a;
        s1 = b;

        unsigned int r = (unsigned int)a + (unsigned int)(a >> 32);
        shmem[threadIdx.x] = r; // Removed atomicAdd, replaced with plain write
        __syncthreads();
    }

    output[blockIdx.x * blockDim.x + threadIdx.x] = shmem[threadIdx.x];
}
