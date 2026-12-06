// task: Cubic 1D Hermite spline interpolation (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - input array of float values to interpolate
//        output_data - output array where interpolated values will be stored
//        num_points - number of points in the input and output arrays
//        x_values - array of x positions corresponding to input data
//        x_interp - value at which to interpolate
// bounds: num_points > 0, x_values is sorted in ascending order
// launch: grid size should be (num_points + 1) / blockDim.x, block size can vary

__device__ float hermite_interpolation(float y0, float y1, float m0, float m1, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return (2.0f * t3 - 3.0f * t2 + 1.0f) * y0 +
           (-2.0f * t3 + 3.0f * t2) * y1 +
           (t3 - 2.0f * t2 + t) * m0 +
           (t3 - t2) * m1;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_points, const float* x_values, float x_interp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        int i = 0;
        while (i < num_points - 1 && x_values[i] <= x_interp) {
            ++i;
        }

        if (i == 0) {
            output_data[idx] = input_data[0];
        } else if (i >= num_points) {
            output_data[idx] = input_data[num_points - 1];
        } else {
            float h = x_values[i] - x_values[i - 1];
            float t = (x_interp - x_values[i - 1]) / h;

            float y0 = input_data[i - 1];
            float y1 = input_data[i];

            // Compute Hermite basis functions
            float m0 = (input_data[i] - input_data[i - 1]) / h;
            float m1 = m0; // Assuming a simple gradient for now

            output_data[idx] = hermite_interpolation(y0, y1, m0, m1, t);
        }
    }
}
