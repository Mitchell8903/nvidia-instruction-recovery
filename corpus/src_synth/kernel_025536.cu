// task: Generate interaction terms (product of two features) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output - pointer to store the result (float*), input1 - first feature array (const float*), input2 - second feature array (const float*), n - number of elements (int)
// bounds: output must be at least n elements long, input1 and input2 must be at least n elements long
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0 && idx < n) {
        output[idx] = input1[idx] * input2[idx];
        __syncthreads();
    }
}
