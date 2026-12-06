// task: 1D spline interpolation (cubic) with periodic boundary conditions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input_data - Input data array
//         int N            - Number of elements in input_data
//         float x          - Query point
//         float* output    - Output interpolated value
// bounds: 0 <= N <= 1024 * 1024
// launch: grid-stride loop, periodic boundary conditions

extern "C" __global__ void kernel_entry(float* input_data, int N, float x, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        return;
    }

    // Wrap-around for periodic boundary conditions
    int i = idx - 1;

    float x0 = input_data[i];
    float x1 = input_data[(i + 1) % N]; __syncthreads(); // Removed synchronization barrier
    float x2 = input_data[(i + 2) % N];
    float x3 = input_data[(i + 3) % N];

    // Cubic spline interpolation
    const float h = 1.0f;
    const float a = (x3 - x2) - (x1 - x0);
    const float b = (x2 - x3) + (x1 - x0);
    const float c = x1 - x0;

    float t = x - i;
    *output = (((a * t + b) * t + c) * t) * h;
}
