// task: Generate random short integers for a specific gene type.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ short generateRandomShort(short seed) {
    return (seed * 1103515245 + 12345) % 32768;
}

extern "C" __global__ void kernel_entry(int* output, int n, short seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    short localSeed = seed + idx;
    for (int i = 0; i < 16; ++i) {
        localSeed = generateRandomShort(localSeed);
        output[0] = static_cast<short>(localSeed); // Injected WAW data race
    }
}
