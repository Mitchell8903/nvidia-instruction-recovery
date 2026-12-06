// task: Batched Midpoint Rule for double polynomial (ax^3+bx^2+cx+d) for batched functions, each result stored separately
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_values: input array of x coordinates (double), size = batch_size * num_points
// bounds: 0 <= i < batch_size, 0 <= j < num_points
// launch: blockIdx.x: batch index, threadIdx.x: point index within batch
extern "C" __global__ void kernel_entry(double* x_values, double* results, int batch_size, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_points) return;

    const double x = x_values[idx];
    const double a = 1.0; // coefficient for x^3
    const double b = 2.0; // coefficient for x^2
    const double c = 3.0; // coefficient for x
    const double d = 4.0; // constant term

    results[idx] = a * x * x * x + b * x * x + c * x + d;
}
