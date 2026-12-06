// task: Generate uniform unsigned int numbers (Philox4x32-10) using per-thread counters for state.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned int philox_next(unsigned int *key, unsigned int *counter) {
    const unsigned int a = 2463534242u;
    unsigned int carry = 1u;

    counter[0] += a;
    carry += (counter[0] < a);
    counter[1] += carry;
    carry += (counter[1] < carry);

    counter[2] += a;
    carry += (counter[2] < a);
    counter[3] += carry;

    unsigned int t = key[0];
    key[0] = (a * key[1]) + counter[0];
    t ^= key[0];

    t = (t << 7) | (t >> 25);
    key[1] = (a * key[2]) + counter[1];
    t ^= key[1];

    t = (t << 7) | (t >> 25);
    key[2] = (a * key[3]) + counter[2];
    t ^= key[2];

    t = (t << 7) | (t >> 25);
    key[3] = (a * key[0]) + counter[3];
    t ^= key[3];

    return t;
}

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed, unsigned int count) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    unsigned int key[4] = {seed + tid * 1024u, seed + tid * 512u, seed + tid * 256u, seed + tid};
    unsigned int counter[4] = {1u, 0u, 0u, 0u};

    output[tid] = philox_next(key, counter); // Removed atomicWrite
}
