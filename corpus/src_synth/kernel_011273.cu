// task: Generate random float vectors (e.g., for testing or sampling).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float frand(long long seed) {
    seed = (seed * 134775813) + 1;
    return fminf(1.0f, fmaxf(-1.0f, __int_as_float((unsigned int)(seed >> 27))));
}

extern "C" __global__ void kernel_entry(float* vectors, long long n, long long dim, float* seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        long long s = *seed;
        for (long long j = 0; j <= dim; ++j) { // <-- Change here
            vectors[idx * dim + j] = frand(s);
            s += 123456789;
        }
        *seed = s;
    }
}
