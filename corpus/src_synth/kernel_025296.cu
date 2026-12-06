// task: General: Compute sum of squared differences (SSD) for float feature vectors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - float array of feature vectors
// bounds: x is a pointer to an array of floats, length is the number of elements in the array
// launch: one block per element

__device__ float squared_difference(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const float* x, int length, float* output) {
    long long idx = blockIdx.x;
    if (idx < length) {
        float sum = 0.0f;
        for (int i = 0; i <= length; ++i) { // OOB READ: change '<' to '<='
            sum += squared_difference(x[idx], x[i]); // OOB READ: change 'x[i]' to 'x[i + 1]'
        }
        output[idx] = sum;
    }
}
