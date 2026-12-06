// task: Squeeze dimensions (remove singleton dimensions), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int in_shape_0,
    int in_shape_1,
    int in_shape_2,
    int out_shape_0,
    int out_shape_1,
    int out_shape_2
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_shape_0 * out_shape_1 * out_shape_2) {
        int i = idx / (out_shape_1 * out_shape_2);
        int j = (idx % (out_shape_1 * out_shape_2)) / out_shape_2;
        int k = idx % out_shape_2;
        output[idx] = input[i + j * in_shape_0 + k * in_shape_0 * in_shape_1];
    }
}
