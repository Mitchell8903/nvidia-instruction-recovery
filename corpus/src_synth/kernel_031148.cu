// task: Compute curvature of a 3D horizon surface, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data (float[3*n]), output: curvature output (float[n])
// bounds: n > 0
// launch: grid-stride loop, linear memory access
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    const float* data = &input[3 * idx];
    float dx1 = data[0] - input[3 * ((idx > 0) ? (idx - 1) : (n - 1))];
    float dy1 = data[1] - input[3 * ((idx > 0) ? (idx - 1) : (n - 1))];
    float dz1 = data[2] - input[3 * ((idx > 0) ? (idx - 1) : (n - 1))];

    float dx2 = data[0] - input[3 * ((idx < n - 1) ? (idx + 1) : 0)];
    float dy2 = data[1] - input[3 * ((idx < n - 1) ? (idx + 1) : 0)];
    float dz2 = data[2] - input[3 * ((idx < n - 1) ? (idx + 1) : 0)];

    __syncthreads(); // Remove this line to introduce the race

    float dx = dx1 + dx2;
    float dy = dy1 + dy2;
    float dz = dz1 + dz2;

    output[idx] = sqrt(dx * dx + dy * dy + dz * dz);
}
