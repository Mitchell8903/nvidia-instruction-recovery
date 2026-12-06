// task: Generate random int values for initialization, ensuring no duplicates within an individual.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n: number of random integers to generate; seed: initial seed value for PRNG
// bounds: n > 0, seed >= 0
// launch: grid stride loop over n

__device__ int next_random(int *state) {
    *state = (*state * 1103515245 + 12345) & 0x7fffffff;
    return *state;
}

extern "C" __global__ void kernel_entry(int *output, int n, int seed) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    int state = seed + tid;
    output[tid] = next_random(&state);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
