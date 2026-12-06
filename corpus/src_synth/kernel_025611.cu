// task: Apply thresholding to a tensor (float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input tensor, output: output tensor, threshold: threshold value
// bounds: none
// launch: grid-stride loop, block size must be 1 or a power of 2

extern "C" __global__ void kernel_entry(float* input, float* output, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= *reinterpret_cast<long long*>(input)) return;

    __shared__ float shared_input[512];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    if (threadIdx.x < 256) {
        __syncthreads();
    }

    output[idx] = shared_input[threadIdx.x] > threshold ? 1.0f : 0.0f;
}
