// task: Inverse 4x4 integer DCT (int16 to int8, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_ptr: pointer to the input matrix of type int16
// bounds: gridDim.x * blockDim.x = 4, gridDim.y * blockDim.y = 4
// launch: 1D launch with 4x4 blocks

extern "C" __global__ void kernel_entry(int16_t* input_ptr) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row >= 4 || col >= 4) return;

    // Indices in linearized form
    const long long idx = row * 4 + col;

    // Inverse DCT coefficients (simplified version)
    const float inv_sqrt_2 = 1.0 / sqrt(2.0);
    const float a0 = 1.0 / 4.0;
    const float a1 = sqrt(2.0) / 4.0;

    int16_t a[4];
    a[0] = input_ptr[idx + 0 * 4 + 0];
    a[1] = input_ptr[idx + 0 * 4 + 1];
    a[2] = input_ptr[idx + 1 * 4 + 0];
    a[3] = input_ptr[idx + 1 * 4 + 1];

    float b[4];
    b[0] = (a[0] + a[2]) * a0;
    b[1] = (a[0] - a[2]) * a1;
    b[2] = (a[1] + a[3]) * a0;
    b[3] = (a[1] - a[3]) * a1;

    int8_t result[4];
    for (int i = 0; i < 4; ++i) {
        result[i] = static_cast<int8_t>(round(b[i]));
    }

    input_ptr[idx + 0 * 4 + 0] = result[0];
    input_ptr[idx + 0 * 4 + 1] = result[1];
    input_ptr[idx + 1 * 4 + 0] = result[2];
    input_ptr[idx + 1 * 4 + 1] = result[3];

    if (threadIdx.x < 2) {
        __syncthreads();
    }
}
