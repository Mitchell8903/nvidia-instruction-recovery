// task: Compute element-wise absolute value of a double vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        output[idx] = fabs(input[idx]);
    }
}
