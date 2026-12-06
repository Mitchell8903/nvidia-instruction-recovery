// task: Zero-fill a float array (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_array - pointer to the float array to zero-fill; N - number of elements in the array
// bounds: N must be non-negative
// launch: grid stride loop, no dynamic memory allocation
extern "C" __global__ void kernel_entry(float* d_array, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    while (idx < N) {
        d_array[idx] = threadIdx.x;  // Injected write-after-write race
        idx += gridDim.x * blockDim.x;
    }
}
