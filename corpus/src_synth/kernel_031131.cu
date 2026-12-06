// task: Velocity analysis (CDP gather semblance calculation), single precision, output velocity spectrum
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - 3D array of seismic data, output_data - 2D array to store velocity spectrum
// bounds: input_data is accessed using indices i, j, k where 0 <= i < width, 0 <= j < depth, 0 <= k < time
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= depth, gridDim.z * blockDim.z == 1

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int depth, int time) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= depth) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < time; ++k) {
        sum += input_data[j * width * time + i * time + k] * input_data[j * width * time + i * time + k];
    }

    __syncthreads(); // Moved inside a branch that depends on threadIdx.x
    if (threadIdx.x % 2 == 0) {
        output_data[j * width + i] = sqrtf(sum / time);
    }
}
