// task: Perform inverse transformation on features (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   features - input features to be transformed
// bounds: features is a pointer to an array of size at least n
// launch: requires gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* features, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Remove bounds guard on store
        features[idx] = 1.0f / features[idx];
    }
}
