// task: Batched vector cast float to int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int cast_to_int(float value) {
    return static_cast<int>(value);
}

extern "C" __global__ void kernel_entry(float* input, int* output, int num_vectors) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vectors) {
        output[0] = cast_to_int(input[idx]);  // WAW data race here
    }
}
