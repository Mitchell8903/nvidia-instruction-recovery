// task: Generate uniform float numbers (Philox4x32-10) for generating random bytes for AES encryption (simulation).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned int philox_core(unsigned int v, unsigned int w, unsigned int c) {
    const unsigned int a = 0x9E3779B9;
    v += a * (c + w);
    w *= a; v ^= w >> 18; w ^= v << 7;
    return v;
}

__device__ void philox4x32_10(unsigned int result[4], unsigned int key[4], unsigned int counter[4]) {
    for (int i = 0; i < 10; ++i) {
        unsigned int w0, w1, w2, w3;
        w0 = philox_core(counter[0], key[0], i);
        w1 = philox_core(counter[1], key[1], i + 1);
        w2 = philox_core(counter[2], key[2], i + 2);
        w3 = philox_core(counter[3], key[3], i + 3);

        result[0] ^= w0; counter[0] += 1;
        result[1] ^= w1; counter[1] += 1;
        result[2] ^= w2; counter[2] += 1;
        result[3] ^= w3; counter[3] += 1;
    }
}

extern "C" __global__ void kernel_entry(unsigned int *result, unsigned int *key, unsigned int *counter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int local_result[4];

    philox4x32_10(local_result, key, counter);

    if (idx < 4) {
        result[idx] = local_result[idx]; // OOB write
    }
}
