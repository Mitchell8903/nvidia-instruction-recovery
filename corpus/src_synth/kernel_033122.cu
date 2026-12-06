// task: Generate 64-bit random seed using `unsigned long long` LCG (per thread, global state)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value (unsigned long long)
// bounds: none
// launch: global, 1D block of any size
extern "C" __global__ void kernel_entry(unsigned long long* seed) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned long long a = 6364136223809653741ULL;
    unsigned long long c = 1ULL;

    // LCG formula: (a * Xn + c) % m
    __syncthreads(); // Remove this line to introduce the race condition
    seed[tid] = (a * seed[tid] + c) & 0xFFFFFFFFFFFFFFFFULL;
}
