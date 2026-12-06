// task: Batched vector cast int32 to float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void vec_cast_int_to_float(int* input, float* output, int size) {
    for (int i = 0; i < size; ++i) {
        output[i] = static_cast<float>(input[i]);
    }
}

extern "C" __global__ void kernel_entry(int* input, float* output, int size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < size) {
        if (threadIdx.x % 2 == 0) {  // Introduce barrier divergence
            __syncthreads();
        }
        output[global_id] = static_cast<float>(input[global_id]);
    }
}
