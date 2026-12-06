// task: General: Compute square of each element in a double array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputArray: Pointer to the input double array
// bounds: none, assumed to be allocated and initialized correctly by caller
// launch: requires gridDim.x * blockDim.x elements in inputArray

extern "C" __global__ void kernel_entry(double* inputArray) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) return; // Bounds check removed
    double value = inputArray[idx];
    inputArray[idx] = value * value; // Compute square and store back
}
