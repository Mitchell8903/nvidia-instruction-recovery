// task: Calculate average projection along Z-axis for 3D volume (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input 3D volume data in float format, size NxNxN
// bounds: input_data is a valid pointer to an NxNxN array of floats
// launch: gridDim.x * blockDim.x >= N, where N is the dimension of the volume

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int z = 0; z < N; ++z) {
        int global_idx = idx + z * N * N;
        sum += input_data[global_idx];
    }
    output[idx] = sum / N; // Remove __syncthreads()
}
