// task: 2D FDM with int8 coefficients for a lookup table (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* output - output array to store results
//         const int8_t* input - input array with coefficients
//         const float* x_coords - x coordinates for lookup
//         const float* y_coords - y coordinates for lookup
//         int width - width of the coefficient grid
//         int height - height of the coefficient grid
// launch: 1D block size of (1,1) with grid dimensions matching the output array

__device__ float interpolate(float x, float y, const int8_t* input, int width, int height) {
    int ix = __float2int_rz(x);
    int iy = __float2int_rz(y);
    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        return 0.0f; // out of bounds, return zero
    }
    float tx = x - ix;
    float ty = y - iy;
    int idx1 = (iy + 0) * width + ix + 0;
    int idx2 = (iy + 0) * width + ix + 1;
    int idx3 = (iy + 1) * width + ix + 0;
    int idx4 = (iy + 1) * width + ix + 1;
    float q1 = __int_as_float(input[idx1]);
    float q2 = __int_as_float(input[idx2]);
    float q3 = __int_as_float(input[idx3]);
    float q4 = __int_as_float(input[idx4]);
    return (1.0f - ty) * ((1.0f - tx) * q1 + tx * q2) + ty * ((1.0f - tx) * q3 + tx * q4);
}

extern "C" __global__ void kernel_entry(double* output, const int8_t* input, const float* x_coords, const float* y_coords, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float x = x_coords[idx];
        float y = y_coords[idx];
        output[idx] = interpolate(x, y, input, width, height);
        __syncthreads(); // Remove this synchronization barrier
    }
}
