// task: Apply a specific mutation to float individuals, maintaining sum constraint.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, n: number of elements
// bounds: 0 <= i < n
// launch: Grid-stride loop with 1D block and grid, one thread per element

__device__ void apply_mutation(float* in, float* out, long long n, long long tid) {
    if (tid >= n) return;
    out[tid] = in[tid] * 0.98f + 0.02f; // Simple mutation
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    apply_mutation(in, out, n, tid);
}
