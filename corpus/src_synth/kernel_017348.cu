// task: Compute absolute value of float array (float array, in-place update)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* arr, size_t n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;
    
    arr[idx] = fabs(arr[idx]);
}
