// task: Update particle positions (float) with explicit `round_to_nearest` precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos float pointer to particles' positions, n number of particles
// bounds: 0 <= idx < n
// launch: 1D grid, 1D block

__device__ __forceinline__ float round_to_nearest(float value) {
    return floorf(value + 0.5f);
}

extern "C" __global__ void kernel_entry(float* pos, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(n)) { // Change < to <=
        pos[idx] = round_to_nearest(pos[idx]);
    }
}
