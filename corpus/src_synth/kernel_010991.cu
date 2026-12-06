// task: Generate asset paths for stress testing with GARCH (float, specific scenarios, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* inputArray - input array of data
// bounds: inputArray is at least 1024 elements long
// launch: grid size multiple of 32, block size 32

extern "C" __global__ void kernel_entry(float* inputArray) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1024) return;

    // Example operation: square each element
    inputArray[index] *= inputArray[index];
}
