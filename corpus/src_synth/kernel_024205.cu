// task: B-spline 1D interpolation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: array of data points, n_points: number of points, x_in: input value to interpolate, result_out: output interpolated value
// bounds: n_points > 0, x_in within range of input data
// launch: grid size multiple of block size

extern "C" __global__ void kernel_entry(const float* input_data, int n_points, float x_in, float* result_out) {
    __shared__ float shared_data[16];

    // Compute thread index and block index
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < 16 && bid * blockDim.x + tid < n_points) {
        shared_data[tid] = input_data[bid * blockDim.x + tid];
    }
    __syncthreads();

    // Compute output value using B-spline interpolation
    float result = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        int index = tid + i;
        if (index >= 0 && index < n_points) {
            float t = x_in - shared_data[index];
            if (t >= 0.0f && t <= 1.0f) {
                result += (1.0f - t) * (1.0f - t) * (1.0f - t) / 6.0f +
                          4.0f * t * (1.0f - t) * (1.0f - t) / 3.0f -
                          6.0f * t * t * (1.0f - t) / 2.0f +
                          4.0f * t * t * t / 3.0f;
            }
        }
    }

    // Write result to output
    if (tid == 0) {
        *result_out = result;
    }
}
