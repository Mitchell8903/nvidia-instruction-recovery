// task: Compute power function (x^y) for an array (float, `__powf`).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats, y - exponent to raise each element by, result - output array where results will be stored
// bounds: x and y are non-empty arrays of the same length, result has enough space for all elements
// launch: grid size = ceil(numElements / blockDim.x), block size = blockDim.x

extern "C" __global__ void kernel_entry(float* x, float* y, float* result, int numElements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        result[idx] = x[idx]; // WAW data race
    }
}
