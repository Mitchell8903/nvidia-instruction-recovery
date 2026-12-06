// task: Float 1D Cubic Spline Interpolation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - float array of control points
// bounds: input_data has at least 4 elements
// launch: (num_points, 1, 1)
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 3) return;

    long long i0 = idx;
    long long i1 = idx + 1;
    long long i2 = idx + 2;
    long long i3 = idx + 3;

    float x = idx; // Assuming linear indexing for simplicity
    float h = 1.0f; // Distance between control points

    float xi0 = input_data[i0];
    float xi1 = input_data[i1];
    float xi2 = input_data[i2];
    float xi3 = input_data[i3];

    float a0 = xi3 - xi2 - (xi1 + xi0) * h;
    float a1 = xi0 - xi1 - xi2 + xi3;
    float a2 = 3.0f * (xi1 + xi0) - 2.0f * xi3 - xi2;
    float a3 = 2.0f * (xi3 - xi0);

    float t = x - i0;
    float result = a0 + t * (a1 + t * (a2 + t * a3));

    output_data[idx] = result; // Original line
    output_data[idx + 1] = result; // Out-of-bounds write
}
