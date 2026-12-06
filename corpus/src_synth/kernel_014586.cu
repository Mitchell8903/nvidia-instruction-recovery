// task: Generate uniform float numbers (Threefry4x32-20) with global memory state array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: pointer to initial seed in global memory
// bounds: seed size must be a multiple of 16 (4 uints)
// launch: gridDim.x * blockDim.x should equal seed size

__device__ __forceinline__ unsigned Threefry4x32(unsigned x0, unsigned x1, unsigned x2, unsigned x3) {
    static const unsigned A = 0x5851F42D;
    static const unsigned B = 0x1C96BC37;
    static const unsigned M = 0x86515841;

    for (int i = 0; i < 20; ++i) {
        x0 += A * x1; x1 += x0; x0 = (x0 << 7) | (x0 >> 25);
        x3 += B * x2; x2 += x3; x3 = (x3 << 9) | (x3 >> 23);
        x1 += A * x2; x2 += x1; x1 = (x1 << 13) | (x1 >> 19);
        x0 += B * x3; x3 += x0; x0 = (x0 << 17) | (x0 >> 15);
    }

    return x0;
}

extern "C" __global__ void kernel_entry(unsigned* seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    unsigned s[4];
    s[0] = seed[idx * 4 + 0];
    s[1] = seed[idx * 4 + 1];
    s[2] = seed[idx * 4 + 2];
    s[3] = seed[idx * 4 + 3];

    unsigned r = Threefry4x32(s[0], s[1], s[2], s[3]);

    // Normalize to [0, 1)
    float frand = (float)r / (1ULL << 32);

    seed[idx] = *reinterpret_cast<unsigned*>(&frand);
}
