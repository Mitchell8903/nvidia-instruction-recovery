// task: Element-wise reciprocal square root operation (rsqrt(x)) for float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: 0 <= i < N where N is gridDim.x * blockDim.x
// launch: kernel must be launched with a 1D grid and block size equal to the number of elements
extern "C" __global__ void kernel_entry(float* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float value = x[idx]; // Read happens here
        __syncthreads(); // Missing synchronization barrier
        if (value > 0.0f) {
            x[idx] = rsqrt(value); // Write happens after read
        } else {
            x[idx] = 0.0f; // Avoid taking the reciprocal square root of non-positive values
        }
    }
}
