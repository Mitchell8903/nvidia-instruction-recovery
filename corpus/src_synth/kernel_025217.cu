// task: General: Initialize a float array with a constant value
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - output array to initialize; n - number of elements; val - value to set
// bounds: n > 0
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(float* arr, int n, float val) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Injected WAW data race vulnerability by removing the atomic write
        arr[tid] = val;  // Non-atomic write
    }
}
