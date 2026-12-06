// task: Subpixel refinement with polynomial curve fitting (float costs, higher order)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data
//         output_data: float pointer to output data
//         x_points: array of x coordinates as floats
//         y_points: array of y coordinates as floats
//         num_points: number of points in the arrays
// bounds: input_data and output_data must be valid pointers for num_points elements
// launch: grid size should match the number of points, block size 1

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float* x_points, float* y_points, int num_points) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_points) return;

    float x = x_points[index];
    float y = y_points[index];

    // Polynomial curve fitting logic here
    // Example: 3rd order polynomial
    float a0 = -1.5;
    float a1 = 2.0;
    float a2 = -0.5;
    float a3 = 1.0;

    output_data[index + 1] = a0 + a1 * x + a2 * x * x + a3 * x * x * x; // Out-of-bounds write
}
