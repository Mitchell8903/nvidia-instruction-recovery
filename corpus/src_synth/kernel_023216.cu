// task: Trapezoidal Rule for float semicircle top half (sqrt(1-x^2)) with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define PI 3.14159265358979323846f

__device__ float trapezoidal_rule(float start, float end, int num_segments) {
    float h = (end - start) / num_segments;
    float result = 0.5 * (sqrt(1 - start * start) + sqrt(1 - end * end));
    for (int i = 1; i < num_segments; ++i) {
        float x = start + i * h;
        result += sqrt(1 - x * x);
    }
    return result * h;
}

__device__ float runge_rule(float estimate, float h) {
    float error_estimate = (estimate / 3.0f) * ((h * h) / 12.0f);
    return error_estimate;
}

extern "C" __global__ void kernel_entry(char* result_ptr, const char* args, size_t args_size, const char* bounds, size_t bounds_size, const char* launch, size_t launch_size) {
    int num_segments = ((int*)args)[0];
    float start = 0.0f;
    float end = 1.0f;

    float estimate = trapezoidal_rule(start, end, num_segments);
    // Missing __syncthreads() here

    float error_estimate = runge_rule(estimate, (end - start) / num_segments);

    // Store results in global memory
    ((float*)result_ptr)[0] = estimate;
    ((float*)result_ptr)[1] = error_estimate;
}
