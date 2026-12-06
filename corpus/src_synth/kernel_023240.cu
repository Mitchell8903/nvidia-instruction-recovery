// task: Romberg Integration (first Richardson step) for float natural logarithm (log(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input array of floats, n - number of elements in the array
// bounds: n > 0, x[i] > 0 for all i
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* x, float* result, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = log(x[idx]);
    }
}
