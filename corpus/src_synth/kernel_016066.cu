// task: Calculate 3D pseudo-adiabatic lapse rate (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   h_out    [output array to store the lapse rates]
// bounds: h_out must be allocated with size of gridDim.x * blockDim.x * 3 for each element
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(float* h_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 2) { // Introduce divergence in the barrier
        float lapse_rate = -0.0065f; // Standard atmospheric lapse rate in K/m
        h_out[idx] = lapse_rate;
    }
    __syncthreads(); // Barrier that causes divergence if threadIdx.x >= 2
}
