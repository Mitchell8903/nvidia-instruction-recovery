// task: Feature pyramid network (FPN) top-down pathway (element-wise add, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out[out_data] - output data pointer
//         in1[in_data1] - first input data pointer
//         in2[in_data2] - second input data pointer
//         n_elements[n_elements] - number of elements to process
// bounds: n_elements must be a positive integer
// launch: gridDim.x * blockDim.x >= n_elements

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* out, const float* in1, const float* in2, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) {
        return;
    }

    // Injected WAW data race vulnerability
    out[idx] = add(in1[idx], in2[idx]);  // Non-atomic write instead of atomicAdd
}
