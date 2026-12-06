// task: Generate uniform double numbers (Xoroshiro128+) and quantize to int16 range [-32768, 32767].
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for Xoroshiro128+ generator, range [0, 0xFFFFFFFFFFFFFFFF]
// bounds: seed must be non-zero
// launch: grid-stride loop; any positive block size

extern "C" __global__ void kernel_entry(unsigned long long *seed) {
    unsigned long long s[2];
    s[0] = seed[blockIdx.x * blockDim.x + threadIdx.x];
    s[1] = s[0] * 6364136223852987985ULL + 1;
    
    // Generate random double
    unsigned long long x = s[0] ^ (s[0] << 21);
    x = x ^ (x >> 24);
    s[0] = s[1];
    s[1] = s[1] * 6364136223852987985ULL + 1;
    x = x ^ (s[0] ^ (s[0] >> 42));
    
    double r = 2.0 * ((x / 4294967296.0) - 1.0); // Convert to [-1, 1]
    
    // Quantize to int16 range
    int16_t quantized = __float2int_rn(r * 32768.0);
    
    // Store result
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    seed[blockIdx.x * blockDim.x + threadIdx.x] = quantized;
}
