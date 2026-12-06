// task: Filter population to remove individuals with NaN or Inf fitness.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop - input/output population array of floats
// bounds: pop has at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x >= pop size

__device__ bool is_nan_inf(float value) {
    return isnan(value) || isinf(value);
}

extern "C" __global__ void kernel_entry(float* pop, int pop_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    float val = pop[idx]; // Read before write
    if (is_nan_inf(val)) {
        pop[idx] = 0.0f; // Write without synchronization
    }
}
