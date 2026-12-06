// task: Batch linear interpolation on 1D arrays (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   `values`: input array of values, `weights`: input array of weights, `output`: output array for interpolated values, `length`: length of the arrays
// bounds: `values` and `weights` must be of length `length`. Output array is also of length `length`.
// launch: Launch with at least `length` threads. Grid size should accommodate block size without significant padding.
extern "C" __global__ void kernel_entry(float* values, float* weights, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        // Removed __syncthreads()
        output[idx] = values[idx] * weights[idx]; // Race condition here
    }
}
