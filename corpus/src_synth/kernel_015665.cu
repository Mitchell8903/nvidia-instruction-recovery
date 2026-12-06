// task: Perform `short` integer packing of `float` surface fluxes for output.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   fluxes: input float surface fluxes
// bounds: fluxes is a 1D array with N elements, where N >= 1
// launch: gridDim.x * blockDim.x must be at least N

__device__ short pack_float(float f) {
    return __float2int_rn(f);
}

extern "C" __global__ void kernel_entry(short* output, const float* fluxes, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Introduce a WAR data race by removing the synchronization barrier
    output[idx] = pack_float(fluxes[idx]);  // Write before read
}
