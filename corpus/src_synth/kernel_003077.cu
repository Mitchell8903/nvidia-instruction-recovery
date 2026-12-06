// task: Generate random numbers using a global seed and atomic increment (uint).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: global seed for random number generation, out: output array of random numbers
// bounds: out must be at least 'count' elements long
// launch: threads per block and blocks per grid should be large enough to cover the count without overflow

extern "C" __global__ void kernel_entry(unsigned int *seed, unsigned int *out, size_t count) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int local_seed = atomicAdd(seed, 1);
    if (threadIdx.x < 128) { // Introduce barrier divergence
        __syncthreads(); // This will cause a synccheck error if the condition is not met by all threads
    }
    out[idx] = __popc(local_seed ^ (local_seed >> 32));
}
