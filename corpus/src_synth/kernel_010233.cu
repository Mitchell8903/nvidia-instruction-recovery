// task: Filter out paths with NaN or Inf values (double) using isnan and isinf.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_paths: input array of doubles, d_mask: output mask array
// bounds: path_len is positive
// launch: grid-stride loop

__device__ bool check_valid(double value) {
    return !isnan(value) && !isinf(value);
}

extern "C" __global__ void kernel_entry(double *d_paths, char *d_mask, int path_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= path_len) {  // Remove bounds guard
        d_mask[idx] = check_valid(d_paths[idx]);  // Shift read index by +1
    }
}
