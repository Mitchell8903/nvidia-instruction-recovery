// task: Riemann Left Sum for double sine function (sin(x)) with shared memory reduction with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double sin(double x) {
    return x - (x * x * x) / 6 + (x * x * x * x * x) / 120;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int N, double dx) {
    extern __shared__ double sdata[];
    const long long tid = threadIdx.x;
    const long long bid = blockIdx.x;
    const long long i = bid * blockDim.x + tid;

    if (i >= N) return;

    // Apply L1 cache hint
    sdata[tid] = sin(input[i]);
    
    // Perform shared memory reduction with L1 cache hints
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads();

    // Write result to global memory
    if (tid == 0) {
        output[bid] = sdata[0] * dx;
    }
}
