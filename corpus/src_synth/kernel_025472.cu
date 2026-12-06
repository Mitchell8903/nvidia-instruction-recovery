// task: Apply element-wise inverse square root for normalization (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *data, int size
// bounds: data is not null, size > 0
// launch: any grid and block config that fits the available resources

__device__ float inv_sqrt(float x) {
    return 1.0f / sqrtf(x);
}

extern "C" __global__ void kernel_entry(float *data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) {  // Injection: Change "<" to "<="
        data[idx] = inv_sqrt(data[idx]);
    }
}
