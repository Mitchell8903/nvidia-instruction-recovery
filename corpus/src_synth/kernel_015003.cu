// task: Simulate knock-on electron production (delta-rays) (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, float* type
// bounds: grid_size > 0, block_size > 0
// launch: grid_size * block_size == num_elements

__device__ void safe_access(float* arr, long long idx) {
    if (idx >= 0 && idx < blockDim.x * blockIdx.x * gridDim.x) {
        // Dummy operation to simulate access
        float value = arr[idx];
    }
}

extern "C" __global__ void kernel_entry(float* in_data) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    safe_access(in_data, tid);  // WAW race introduced here: multiple threads write to the same memory address
}
