// task: Cubic interpolation resampling (double, arbitrary ratio downsampling)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_output: output array, double* [out]
//         h_input: input array, double* [in]
//         width_in: input width, int [in]
//         height_in: input height, int [in]
// bounds: 0 <= x < width_in, 0 <= y < height_in
// launch: grid stride loop with block size (16, 16), minimum of 1 block in each dimension

__device__ double cubic_interpolate(double* h_input, int width_in, int height_in, double x, double y) {
    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    double fx = x - xi;
    double fy = y - yi;

    double v00 = h_input[(yi * width_in + xi)];
    double v10 = h_input[(yi * width_in + (xi + 1))];
    double v20 = h_input[(yi * width_in + (xi + 2))];
    double v30 = h_input[(yi * width_in + (xi + 3))];

    double v01 = h_input[((yi + 1) * width_in + xi)];
    double v11 = h_input[((yi + 1) * width_in + (xi + 1))];
    double v21 = h_input[((yi + 1) * width_in + (xi + 2))];
    double v31 = h_input[((yi + 1) * width_in + (xi + 3))];

    double v02 = h_input[((yi + 2) * width_in + xi)];
    double v12 = h_input[((yi + 2) * width_in + (xi + 1))];
    double v22 = h_input[((yi + 2) * width_in + (xi + 2))];
    double v32 = h_input[((yi + 2) * width_in + (xi + 3))];

    double v03 = h_input[((yi + 3) * width_in + xi)];
    double v13 = h_input[((yi + 3) * width_in + (xi + 1))];
    double v23 = h_input[((yi + 3) * width_in + (xi + 2))];
    double v33 = h_input[((yi + 3) * width_in + (xi + 3))];

    double a0 = -fx / 6.0 + 2.5 * fx / 3.0 - 4.0 / 3.0 + 17.0 / 6.0;
    double b0 = fx / 6.0 - fx / 2.0 + 5.0 / 6.0;
    double c0 = -fx / 6.0 + fx / 2.0 - 4.0 / 3.0 + 17.0 / 6.0;
    double d0 = fx / 6.0 - fx / 3.0 + 5.0 / 6.0;

    double a1 = -fy / 6.0 + 2.5 * fy / 3.0 - 4.0 / 3.0 + 17.0 / 6.0;
    double b1 = fy / 6.0 - fy / 2.0 + 5.0 / 6.0;
    double c1 = -fy / 6.0 + fy / 2.0 - 4.0 / 3.0 + 17.0 / 6.0;
    double d1 = fy / 6.0 - fy / 3.0 + 5.0 / 6.0;

    return a0 * v00 + b0 * v10 + c0 * v20 + d0 * v30 +
           a1 * v01 + b1 * v11 + c1 * v21 + d1 * v31 +
           a0 * v02 + b0 * v12 + c0 * v22 + d0 * v32 +
           a1 * v03 + b1 * v13 + c1 * v23 + d1 * v33;
}

extern "C" __global__ void kernel_entry(double* d_output, double* h_input, int width_in, int height_in) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < static_cast<long long>(width_in / 4) && y < static_cast<long long>(height_in / 4)) {
        double fx = static_cast<double>(threadIdx.x) * 4.0 / blockDim.x;
        double fy = static_cast<double>(threadIdx.y) * 4.0 / blockDim.y;

        d_output[(y * (width_in / 4)) + x] = cubic_interpolate(h_input, width_in, height_in, fx + x, fy + y);
    }
}
