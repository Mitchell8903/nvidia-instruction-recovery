// task: Perform parallel linear regression to correct retention time drift (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float* x, float* y, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

__device__ float norm_squared(float* x, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * x[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_times, float* corrected_times, int batch_size, int num_points) {
    int batch_id = blockIdx.x;
    int point_id = blockIdx.y * blockDim.x + threadIdx.x;

    if (batch_id < batch_size && point_id < num_points) {
        long long global_index = static_cast<long long>(batch_id) * num_points + point_id;

        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_xy = 0.0f;
        float sum_xx = 0.0f;

        for (int i = 0; i < num_points; ++i) {
            int idx1 = global_index + static_cast<long long>(i);
            int idx2 = global_index + static_cast<long long>(num_points - i - 1);

            float x1 = input_times[idx1];
            float y1 = corrected_times[idx1];

            float x2 = input_times[idx2];
            float y2 = corrected_times[idx2];

            sum_x += x1;
            sum_y += y1;
            sum_xy += x1 * y2; // WAW race here
            sum_xx += x1 * x1;
        }

        // Linear regression coefficients
        float numerator = num_points * sum_xy - sum_x * sum_y;
        float denominator = num_points * sum_xx - sum_x * sum_x;

        if (denominator != 0.0f) {
            float slope = numerator / denominator;
            float intercept = (sum_y - slope * sum_x) / num_points;

            // Apply correction
            corrected_times[global_index] += slope * (input_times[global_index] - input_times[global_index]);
        }
    }
}
