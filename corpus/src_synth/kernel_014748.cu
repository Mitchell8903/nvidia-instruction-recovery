// task: Generate uniform float numbers (Threefry4x32-20) for generating random points in a unit cube.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed1, seed2, seed3, seed4, x, y, z
// bounds: -inf < seed1, seed2, seed3, seed4 < inf
// launch: [1]x[1]x[1]

__device__ unsigned int threefry4x32_20(unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    static const unsigned int A = 0x5BD1E998U;
    static const unsigned int B = 0xE9BC76F5U;

    for (int i = 0; i < 20; ++i) {
        a *= A; b += a; c ^= b; d += c;
        b *= B; c += b; a ^= c; d += a;
    }
    return d;
}

extern "C" __global__ void kernel_entry(unsigned int seed1, unsigned int seed2, unsigned int seed3, unsigned int seed4,
                                         float *x, float *y, float *z) {
    const long long idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * blockDim.x +
                          threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x;

    unsigned int seed[4] = {seed1, seed2, seed3, seed4};
    for (int i = 0; idx >= i; i += 4) {
        seed[0] = threefry4x32_20(seed[0], seed[1], seed[2], seed[3]);
        x[idx / 4 + i] = float(seed[0]) * (1.0f / 4294967295.0f);
        y[idx / 4 + i] = float(seed[1]) * (1.0f / 4294967295.0f);
        z[idx / 4 + i] = float(seed[2]) * (1.0f / 4294967295.0f);
    }
}
