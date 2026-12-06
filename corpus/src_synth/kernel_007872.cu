// task: Compute `int8` phase indices for particles within mixed-phase regions
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_x:     [float*]  particle x coordinates
//         p_y:     [float*]  particle y coordinates
//         p_z:     [float*]  particle z coordinates
//         phase:   [int8_t*] phase indices for each particle
// bounds: p_x, p_y, p_z are arrays of length N
// launch: N threads, no shared memory

__device__ int get_phase_index(float x, float y, float z) {
    // Placeholder for actual phase index calculation logic
    return 0;
}

extern "C" __global__ void kernel_entry(float* p_x, float* p_y, float* p_z, int8_t* phase, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        phase[idx] = get_phase_index(p_x[idx], p_y[idx], p_z[idx]);
    }
}
