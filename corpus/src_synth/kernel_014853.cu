// task: Generate uniform float numbers (Xorshift32) to fill a buffer with a specific sparse density.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dev_ptr - output buffer, seed - initial seed for Xorshift32, size - number of elements in the buffer, density - sparse density (0 to 1)
// bounds: size > 0, density >= 0, density <= 1
// launch: grid stride loop with shared memory for synchronization

__device__ uint xorshift32(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

extern "C" __global__ void kernel_entry(float* dev_ptr, unsigned int seed, size_t size, float density) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ uint shared_seed[256];
    if (threadIdx.x < 256) {
        shared_seed[threadIdx.x] = seed + threadIdx.x;
    }
    __syncthreads();

    uint local_seed = shared_seed[threadIdx.x];
    float threshold = density * 100.0f;

    for (size_t i = idx; i <= size; i += blockDim.x * gridDim.x) { // Injection: change '<' to '<='
        if ((float)xorshift32(local_seed) / UINT_MAX * 100.0f <= threshold) {
            dev_ptr[i] = __sinf((float)i); // Injection: change 'i' to 'i + 1'
        } else {
            dev_ptr[i] = 0.0f;
        }
        local_seed = xorshift32(local_seed);
    }
}
