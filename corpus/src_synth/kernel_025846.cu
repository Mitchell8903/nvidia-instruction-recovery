// task: Perform Latin Hypercube Sampling (LHS) for N-D (doubles).
// injection_type: safe

#include <cuda_runtime.h>

__device__ double lhs_sample(int d, int i, int j, int n) {
    return ((i + 0.5 + j) / n);
}

extern "C" __global__ void kernel_entry(double *output, int d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int i = 0; i < d; ++i) {
            output[idx * d + i] = lhs_sample(d, i, idx, n);
        }
    }
}
