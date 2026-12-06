// task: Compute absolute difference (float) between simulated and target values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float fast_abs(float f) {
    return f * copysignf(1.0f, f);
}

extern "C" __global__ void kernel_entry(float* dev_simulated, const float* dev_target, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        float sim_val = fast_abs(dev_simulated[idx] - dev_target[idx]);  // Moved read before write
        dev_simulated[idx] = fast_abs(sim_val);
    }
}
