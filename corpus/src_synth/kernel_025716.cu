// task: Generate uniform doubles (0,1) into shared memory per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of doubles to generate per block
// bounds: N > 0
// launch: grid-stride loop over blocks

__device__ double gen_uniform_double() {
    unsigned long long seed = __mul24(clock64(), threadIdx.x);
    return double(seed) / double(ULLONG_MAX);
}

extern "C" __global__ void kernel_entry(int N, double* output) {
    extern __shared__ double shared_memory[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long shared_idx = threadIdx.x;

    for (int i = 0; i < N; i += blockDim.x) {
        if (idx + i >= N) break;
        shared_memory[shared_idx] = gen_uniform_double();

        if (threadIdx.x == 0) {
            output[idx + i] = shared_memory[shared_idx];
        }

        __syncthreads(); // Removed synchronization barrier
    }
}
