// task: Calculate 3D float power spectrum from complex float2 FFT output
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to complex float2 FFT output, sizeX: int, sizeY: int, sizeZ: int, output: pointer to store 3D power spectrum
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: grid dim (sizeX/32, sizeY/32, sizeZ), block dim (32, 32, 1)

__device__ float complex_power(float2 c) {
    return c.x * c.x + c.y * c.y;
}

extern "C" __global__ void kernel_entry(float2* input, int sizeX, int sizeY, int sizeZ, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;

    if (x >= sizeX || y >= sizeY || z >= sizeZ) return;

    long long linearIndex = ((long long)z * sizeY + y) * sizeX + x;
    float2 complexValue = input[linearIndex];
    float power = complex_power(complexValue);

    // Injected barrier-divergence bug
    if (threadIdx.x < 16) { __syncthreads(); }

    output[linearIndex] = power;
}
