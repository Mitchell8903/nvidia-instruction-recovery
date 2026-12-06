// task: Compute atmospheric optical depth from aerosol and cloud properties (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: aerosol properties array [0:N-1], c: cloud properties array [0:N-1]
// bounds: N is positive, arrays are allocated with size N, indices are within [0,N-1]
// launch: gridDim.x * blockDim.x >= N, 1 block per thread required

__device__ float calculate_optical_depth(float aerosol, float cloud) {
    // Example optical depth calculation
    return aerosol + cloud;
}

extern "C" __global__ void kernel_entry(const float* a, const float* c, float* o, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        o[idx] = calculate_optical_depth(a[idx], c[idx]);
    }
}
