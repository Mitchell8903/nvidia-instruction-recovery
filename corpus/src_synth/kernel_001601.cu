// task: Element-wise multiplication for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input1 - Pointer to the first input array
//         input2 - Pointer to the second input array
//         output - Pointer to the output array
// bounds: input arrays must be at least gridDim.x * blockDim.x elements in size
// launch: 1D launch with gridDim.x = ceil(num_elements / blockDim.x)
extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idx] = input1[idx] * input2[idx];
    }
}
