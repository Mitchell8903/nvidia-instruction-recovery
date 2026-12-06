// task: Adaptive Average Pooling to fixed output size (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data, output_data, input_size, output_size
// bounds: input_size >= 1, output_size >= 1
// launch: grid size (output_size), block size (input_size / output_size)

__device__ float avg_pool(float *data, int idx, int input_size, int pool_size) {
    float sum = 0.0f;
    for (int i = idx; i < idx + pool_size && i < input_size; ++i) {
        sum += data[i];
    }
    return sum / pool_size;
}

extern "C" __global__ void kernel_entry(float *input_data, float *output_data, int input_size, int output_size) {
    const int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= output_size) return;

    int pool_size = input_size / output_size;
    int start_idx = output_idx * pool_size;
    // Inject WAW data race by removing the conditional write
    output_data[output_idx] = avg_pool(input_data, start_idx, input_size, pool_size);
}
