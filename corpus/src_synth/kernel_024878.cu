// task: Compute inner product of two sparse vectors with `int8` data and `float` accumulation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: first input vector (int8_t), size: number of elements in each vector, y: second input vector (int8_t)
// bounds: x and y must be allocated with at least 'size' elements each.
// launch: gridDim.x * blockDim.x should be greater than or equal to 'size'
extern "C" __global__ void kernel_entry(const int8_t* x, int size, const int8_t* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) return;

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += static_cast<float>(x[i]) * y[i];
    }

    // Removed __syncthreads() to introduce a race condition
}
