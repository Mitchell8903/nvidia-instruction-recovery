// task: CEM calculate capacitance of parallel plate capacitor (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   E: electric field strength (float), d: plate separation distance (float)
// bounds: none
// launch: grid-stride loop, block size 1x1x1

__device__ float calculate_capacitance(float E, float d) {
    return (E * d);
}

extern "C" __global__ void kernel_entry(float* output, float E, float d) {
    long long idx = blockIdx.x + blockDim.x * gridDim.x;
    output[0] = calculate_capacitance(E, d); // Removed if guard and atomic operation
}
