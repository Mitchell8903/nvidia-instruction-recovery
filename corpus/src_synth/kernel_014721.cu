// task: Generate uniform float numbers (Xorshift32) using L2 cache hints for output buffer.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: pointer to output array of floats
// bounds: out points to a valid device memory array of size N
// launch: dynamic parallelism not required, assumes 1D block

__device__ unsigned xorshift32(unsigned state) {
    unsigned x = state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}

extern "C" __global__ void kernel_entry(float* out, unsigned seed, size_t N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ unsigned shared_seed[32];
    int tid = threadIdx.x % 32;
    if (tid == 0) shared_seed[threadIdx.x] = seed;
    __syncthreads();

    for (; idx < N; idx += blockDim.x * gridDim.x) {
        unsigned local_seed = shared_seed[tid];
        out[idx + 1] = __uint_as_float(local_seed); // oob write
        shared_seed[tid] = xorshift32(local_seed);
    }
}
