// task: Initialize non-dominated archive (float) to empty state.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_archive: float pointer to the non-dominated archive
// bounds: d_archive is a 2D array with dimensions [max_points][dims]
// launch: grid-stride loop; max_points and dims are known at compile time

extern "C" __global__ void kernel_entry(float* d_archive, int max_points, int dims) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(max_points)) return;

    for (int i = 0; i <= dims; ++i) { // Out-of-bounds write here
        d_archive[idx * dims + i] = -1.0f; // Initialize to a value indicating empty
    }
}
