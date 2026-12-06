// task: Clamp array values (double) to a minimum and maximum for path processing.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, min_val: minimum value, max_val: maximum value, N: number of elements
// bounds: in/out arrays must be at least N elements long
// launch: grid-stride loop, block size multiple of 16

extern "C" __global__ void kernel_entry(double* in, double* out, double min_val, double max_val, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Bounds check
    if (idx < 0 || idx >= N) {
        return;
    }

    // Remove __syncthreads() to introduce WAR race
    out[idx] = fmin(fmax(in[idx], min_val), max_val); // Swap read and write without barrier
}
