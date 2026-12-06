// task: Update particle velocities (double3, Leapfrog integration).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v0_in : input velocity buffer
//         a     : acceleration buffer
//         v1_out: output velocity buffer
// bounds: v0_in and a are of size N, v1_out is also of size N
// launch: 1D grid with N blocks

extern "C" __global__ void kernel_entry(const double3* v0_in, const double3* a, double3* v1_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    if (idx >= N) return;

    // Update velocity using Leapfrog integration
    v1_out[idx].x = v0_in[idx].x + 0.5 * a[idx].x; // OOB write: idx is out of bounds by 1
    v1_out[idx].y = v0_in[idx].y + 0.5 * a[idx].y;
    v1_out[idx].z = v0_in[idx].z + 0.5 * a[idx].z;
}
