// task: General: Perform element-wise `log` function to a float array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputArray - pointer to input array, outputArray - pointer to output array, size - number of elements in the array
// bounds: inputArray and outputArray must be valid pointers for the given size
// launch: grid-stride loop with one block per element

__device__ float log_helper(float value) {
    return logf(value);
}

extern "C" __global__ void kernel_entry(float* inputArray, float* outputArray, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Out-of-bounds write: change '<' to '<='
        outputArray[idx] = log_helper(inputArray[idx]); // Out-of-bounds write: change 'outputArray[idx]' to 'outputArray[idx + 1]'
    }
}
