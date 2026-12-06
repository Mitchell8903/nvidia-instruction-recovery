// task: Copy float data from a read-only buffer using `__ldg` to a writable buffer.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: read-only input buffer of floats; dst: writeable output buffer of floats; N: number of elements to copy
// bounds: src and dst must be aligned; N > 0
// launch: grid-stride loop, each thread copies one element

extern "C" __global__ void kernel_entry(float* const src, float* const dst, const int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Introduce a write-after-write race
        dst[idx] = 42.0f; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
