// task: 3D forward Db2 DWT Y-slice processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input[gridDim.x * blockDim.x]: input data, shared by all threads in a block
// bounds: gridDim.x must be a power of 2; blockDim.x must be a power of 2 and <= 512
// launch: [num_blocks, num_threads] = [N/2, N]

__device__ float computeY(float *input, int idx) {
    return input[idx];
}

extern "C" __global__ void kernel_entry(float *output, float *input, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) {
        return;
    }

    // Compute Y-slice processing
    float y_value = computeY(input, idx);
    output[idx] = y_value;

    // Remove the __syncthreads() to introduce a WAR data race
}
