// task: Initialize velocities with zero momentum (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - number of elements
// bounds: N >= 0
// launch: grid stride loop, global memory access

extern "C" __global__ void kernel_entry(float* velocities, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        velocities[idx] = 0.0f; // Removed __syncthreads()
    }
}
