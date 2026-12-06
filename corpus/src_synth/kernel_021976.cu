// task: Perform a batched initialization of int populations.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out: output array of integers to be initialized, N: number of elements in each population, M: number of populations, val: value to initialize with
// bounds: N > 0, M > 0, out is allocated and valid
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(int* out, int N, int M, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        // Intentionally removed the __syncthreads() here
        out[idx] = val;  // WAR race vulnerability
    }
}
