// task: In-place update of ocean surface temperature using bulk formula (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   temp_ptr - pointer to float array containing ocean surface temperatures
// bounds: gridDim.x * blockDim.x must be at least the size of the temperature array
// launch: 1D launch with a grid stride loop

extern "C" __global__ void kernel_entry(float* temp_ptr, const float* bulk_formula_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= *temp_ptr) return; // bounds check
    
    float temp = temp_ptr[idx];
    float param1 = bulk_formula_params[0];
    float param2 = bulk_formula_params[1];
    
    float new_temp = temp + param1 * sin(temp) + param2 * cos(temp);
    
    if (new_temp < -2.0f || new_temp > 50.0f) return; // bounds check
    
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent_thread injection
    
    temp_ptr[idx] = new_temp;
}
