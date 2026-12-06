// task: De-Min-Max scale features (reverse Min-Max scaling) for float data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input data array, y - output data array, n - number of elements, min_val - minimum value of the original range, max_val - maximum value of the original range
// bounds: n > 0, min_val != max_val
// launch: grid-stride loop, each block processes a subset of the data

__device__ float reverse_min_max(float x, float min_val, float max_val) {
    return (x * (max_val - min_val)) + min_val;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        y[idx] = reverse_min_max(x[idx], min_val, max_val);  // Non-atomic write
    }
}
