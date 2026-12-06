// task: Simpson's 1/3 Rule for fixed-point (int8) UDF values from texture memory, accumulating in float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float simpsons_rule(int8_t* udf_values, int num_points) {
    if (num_points % 2 != 0 || num_points < 3) {
        return 0.0f;
    }

    float result = 0.0f;

    for (int i = 1; i < num_points - 1; i += 2) {
        int8_t y0 = udf_values[i - 1];
        int8_t y1 = udf_values[i];
        int8_t y2 = udf_values[i + 1];

        float h = 1.0f; // Assuming uniform spacing
        float term = (y0 * 1.0f / 64.0f) + (y2 * 1.0f / 64.0f) + (y1 * 4.0f / 32.0f);
        result += h * term;
    }

    return result;
}

extern "C" __global__ void kernel_entry(int8_t* udf_values, float* results, int num_points) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_points) {
        return;
    }

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    __syncthreads(); // Move the synchronization barrier here
    results[index] = simpsons_rule(udf_values, num_points);
}
