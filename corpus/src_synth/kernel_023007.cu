// task: Apply absorbing boundary conditions (float) by repositioning to the center of the search space.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reposition(float x, int N) {
    if (x < 0.0f) return x + N;
    if (x >= N) return x - N;
    return x;
}

extern "C" __global__ void kernel_entry(float* in_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    float new_x = reposition(in_data[idx], N);
    in_data[idx] = new_x;
}
