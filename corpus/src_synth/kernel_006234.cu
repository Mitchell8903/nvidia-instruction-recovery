// task: Compute time-step for CFL condition (float, `dt = dx / max_wave_speed`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dt [output], dx [input], max_wave_speed [input]
// bounds: none
// launch: grid-stride loop; any positive grid/block size

__device__ float safe_div(float a, float b) {
    return b == 0.0f ? 1.0e9f : a / b;
}

extern "C" __global__ void kernel_entry(float* dt, float dx, float max_wave_speed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= 1) { // Changed from "<" to "<="
        dt[idx] = safe_div(dx, max_wave_speed);
    }
}
