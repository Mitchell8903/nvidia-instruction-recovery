// task: Upsample feature maps using nearest neighbor (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float interpolate(float value) {
    return value;
}

extern "C" __global__ void kernel_entry(
    float* input, char* input_shape,
    float* output, char* output_shape,
    char* strides_in, char* strides_out
) {
    long long out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= *(output_shape)) return;

    long long in_idx = 0;
    for (int i = 0; i < 4; ++i) {
        in_idx += ((out_idx / (*(strides_out + i))) * (*(strides_in + i)));
    }

    output[out_idx] = interpolate(input[in_idx + 1]); // OOB read here
}
