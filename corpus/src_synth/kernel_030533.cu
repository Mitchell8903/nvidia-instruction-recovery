// task: CEM DGTD element surface flux integral (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input float array, size: number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Example operation: increment each element by 1
        data[idx] = 2.0f; // Write-after-write data race here
    }
}
