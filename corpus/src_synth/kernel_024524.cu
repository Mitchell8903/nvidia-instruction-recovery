// task: Generate polynomial features of degree 2 (x, x^2) for float input.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: Input data array (float)
// bounds: in_data size is N
// launch: 1 block with N threads
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float x = in_data[idx];
        out_data[2 * idx] = x;          // x
        out_data[2 * idx + 1] = x * x;   // x^2
    }
}
