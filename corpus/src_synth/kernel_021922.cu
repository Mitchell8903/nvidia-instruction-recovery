// task: Generate random floats for population initialization with `__ldg` for seeds.
// injection_type: oob_write

#include <cuda_runtime.h>
#define WARP_SIZE 32

extern "C" __global__ void kernel_entry(int* seed_ptr, float* out_ptr, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    unsigned long long seed = *(seed_ptr + tid);
    for (int i = 0; i <= WARP_SIZE; ++i) { // Out-of-bounds write here
        __syncwarp();
        seed = seed * 1664525 + 1013904223;
        float random_float = __ldg(&seed);
        out_ptr[tid] = (random_float - 2.14748e+9) / 4294967296.0f;
    }
}
