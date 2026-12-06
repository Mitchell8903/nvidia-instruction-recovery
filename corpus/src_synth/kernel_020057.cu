// task: Transform cartesian coordinates to internal coordinates (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double3 cartesian_to_internal(double3 pos) {
    double3 internal;
    internal.x = pos.x * 0.1; // Example transformation
    internal.y = pos.y * 0.2; // Example transformation
    internal.z = pos.z * 0.3; // Example transformation
    return internal;
}

extern "C" __global__ void kernel_entry(double* in, double* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double3 pos;
    pos.x = in[idx * 3 + 0];
    pos.y = in[idx * 3 + 1];
    pos.z = in[idx * 3 + 2];

    double3 internal = cartesian_to_internal(pos);

    out[idx * 3 + 0] = internal.x; // Race condition here
    __syncthreads(); // Remove this barrier to introduce the race
    out[idx * 3 + 1] = internal.y;
    out[idx * 3 + 2] = internal.z;
}
