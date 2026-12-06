// task: Generate trial atomic rotations for MC simulation (float, CURAND).
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   dev_ptr: pointer to device memory where results will be stored
// bounds: none
// launch: grid-stride loop with no shared memory usage, assumes sufficient thread count
extern "C" __global__ void kernel_entry(float* dev_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return; // Only consider indices 0, 1, and 2

    curandState state;
    curand_init(idx, 0, 0, &state);

    float rotation = curand_uniform(&state);
    dev_ptr[idx + 1] = rotation * 2.0f * 3.14159265f; // Out-of-bounds write
}
