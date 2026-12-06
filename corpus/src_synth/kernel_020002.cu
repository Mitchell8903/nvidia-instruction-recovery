// task: Map atom types to force field parameters (int to float array lookup).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   atype: input int atom type array; params: output float parameters array
// bounds: 0 <= atype[i] < num_types, params is large enough for all types
// launch: grid-stride loop, block size must be > num_types

__device__ float get_params(int type) {
    const float params[] = {1.0f, 2.0f, 3.0f, 4.0f}; // Example parameters
    return params[type];
}

extern "C" __global__ void kernel_entry(const int* atype, float* params, int num_types) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    params[idx] = get_params(idx); // Removed the conditional guard to introduce WAW race
}
