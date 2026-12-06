// task: Search `float` array for first element within a specified tolerance of another element
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* array - input array, float target - target value, float tolerance - search tolerance
// bounds: none
// launch: none

extern "C" __global__ void kernel_entry(float* array, float target, float tolerance) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Modified line to introduce out-of-bounds read
        if (fabs(array[idx] - target) <= tolerance) {
            // Found the element within tolerance
            // Example: Set a global variable or perform some operation
            extern __shared__ float shared_data[];
            shared_data[0] = array[idx];
            __syncthreads();
            // Additional operations can be performed here
        }
    }
}
