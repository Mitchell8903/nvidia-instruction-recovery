// task: Calculate log-likelihood for a spatial point process model (float, inhomogeneous Poisson)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input points as an array of floats (x, y)
//         data_n - number of input points
//         lambda_field - lambda values at each point in the grid as a 2D float array
//         lambda_field_res - resolution of the lambda field (width, height)
//         output - output log-likelihood as a single float
// bounds: data_n > 0, lambda_field_res.x > 0, lambda_field_res.y > 0
// launch: gridDim.x * blockDim.x >= data_n, gridDim.y * blockDim.y == 1

extern "C" __global__ void kernel_entry(float* data, int data_n, float** lambda_field, dim3 lambda_field_res, float* output) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= data_n) return;

    float x = data[point_idx * 2];
    float y = data[point_idx * 2 + 1];

    // Bounds check for lambda_field access
    int lambda_x = __float2int_rn(x * lambda_field_res.x);
    int lambda_y = __float2int_rn(y * lambda_field_res.y);
    if (lambda_x < 0 || lambda_x >= lambda_field_res.x || lambda_y < 0 || lambda_y >= lambda_field_res.y) return;

    float lambda_val = lambda_field[lambda_y][lambda_x];

    // Calculate log-likelihood for the point
    output[0] -= __logf(lambda_val);
}
