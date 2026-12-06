// task: Sparse scatter with predicate: conditionally write dense vector elements (float, COO, atomics)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ values,
    const int* __restrict__ indices,
    const bool* __restrict__ predicates,
    float* __restrict__ output,
    const int N,
    const int M) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const int i = indices[idx];
        if (i >= 0 && i < M && predicates[idx]) {
            output[i] = values[idx]; // WAW data race vulnerability
        }
    }
}
