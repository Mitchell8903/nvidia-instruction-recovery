// task: 1D lifting scheme DWT update step (Db2.2, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input[0:n-1]: Input data array of floats.
// bounds: n must be a power of 2.
// launch: Grid size should be (n / 256), block size (256, 1, 1).
extern "C" __global__ void kernel_entry(float *input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x * gridDim.x;

    // WAW data race injection
    if (idx < n / 2) {
        input[idx] = 1.0f; // Non-atomic write
    }
}
