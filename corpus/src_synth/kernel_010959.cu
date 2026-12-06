// task: Perform stress test on interest rate derivatives (float, shift yield curve, reprice batch)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to input data array, size - number of elements in data, shift - amount to shift the yield curve
// bounds: data must be non-null and size must be positive
// launch: grid size = ceil(size / 256), block size = 256
extern "C" __global__ void kernel_entry(float* data, int size, float shift) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform the yield curve shift and reprice
    if (threadIdx.x < 128) { __syncthreads(); }
    data[idx] += shift;
}
