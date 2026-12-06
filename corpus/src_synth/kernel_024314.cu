// task: Polynomial 1D extrapolation (degree 2, float)
// injection_type: raw_data_race

// args:   x_values: input array of x coordinates (float), y_values: input array of y coordinates (float), x_target: target x coordinate for extrapolation (float), result_y: output value for extrapolated y (float)
// bounds: x_values and y_values must have at least 3 elements
// launch: grid size 1, block size 1

extern "C" __global__ void kernel_entry(float* x_values, float* y_values, float x_target, float* result_y) {
    int idx = threadIdx.x;
    if (idx == 0) {
        float a, b, c;

        // Calculate coefficients of the polynomial
        a = ((y_values[2] - y_values[1]) * (x_values[1] - x_values[0]) -
             (y_values[1] - y_values[0]) * (x_values[2] - x_values[0])) /
            ((x_values[2] - x_values[1]) * (x_values[1] - x_values[0]));
        b = ((y_values[2] - y_values[1]) * (x_values[0] - x_values[1]) -
             (y_values[1] - y_values[0]) * (x_values[2] - x_values[1])) /
            ((x_values[2] - x_values[1]) * (x_values[1] - x_values[0]));
        c = y_values[0];

        __syncthreads(); // Remove this barrier

        // Extrapolate y value
        float result = a * x_target * x_target + b * x_target + c;
        *result_y = result;
    }
}
