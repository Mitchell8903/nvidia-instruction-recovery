// task: Perform element-wise absolute value (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    data[idx] = -fabsf(data[idx]);  // Changed from atomicAdd to plain non-atomic write
}
