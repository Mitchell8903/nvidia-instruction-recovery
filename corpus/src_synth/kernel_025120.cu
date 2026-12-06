// task: Mean Shift: Identify modes (converged points) in float data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - Pointer to the input data array
// bounds: grid size matches block size, each thread operates on a single element
// launch: 1D grid with number of blocks equal to the size of the input data

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float bandwidth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    float current_point = input_data[idx];
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = 0; i < n; ++i) {
        float distance = fabs(input_data[i] - current_point);
        if (distance <= bandwidth) {
            sum += input_data[i];
            weight_sum += 1.0f;
        }
    }

    float mean_shifted_point = sum / weight_sum;

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    output_data[idx] = mean_shifted_point;
}
