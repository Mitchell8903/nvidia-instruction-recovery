// task: Update `double` stellar age based on core burning rates.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *age : Pointer to the stellar age
// bounds: gridDim.x * blockDim.x threads, each thread processes one element of age array
// launch: 1D launch with number of blocks equal to the size of the age array
extern "C" __global__ void kernel_entry(double *age) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x) {  // Change from idx < gridDim.x * blockDim.x to idx <= gridDim.x * blockDim.x
        // Example update rule: age decreases by a factor of 0.99 per thread
        atomicAdd(age + idx, -age[idx] * 0.99);
    }
}
