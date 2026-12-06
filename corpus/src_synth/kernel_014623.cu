// task: Generate uniform unsigned long long numbers (LCG64) per thread to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: Initial seed value for LCG64, out: Pointer to output array in global memory
// bounds: gridDim.x * blockDim.x must be less than or equal to the size of out
// launch: Launch with at least 1 block and 1 thread

extern "C" __global__ void kernel_entry(unsigned long long seed, unsigned long long* out) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    unsigned long long a = 2862933555773362103ULL;
    unsigned long long c = 1442695040888963407ULL;
    unsigned long long m = 18446744073709551615ULL;

    out[tid] = (a * seed + c) % m;
}
