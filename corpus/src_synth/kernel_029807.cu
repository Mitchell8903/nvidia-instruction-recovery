// task: JFA propagation step, using double-buffering for input/output (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input buffer, out: output buffer, width: image width, height: image height
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate indices
    const long long idx_in = static_cast<long long>(y) * width + x;
    const long long idx_out = idx_in;

    // Shared memory for one row
    __shared__ float s_row[256];

    // Load data into shared memory
    s_row[threadIdx.x] = in[idx_in];
    __syncthreads();

    // Perform JFA propagation step (example: simple averaging)
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        out[idx_out] = (s_row[threadIdx.x - 1] + s_row[threadIdx.x] + s_row[threadIdx.x + 1]) / 3.0f;
    } else {
        out[idx_out] = s_row[threadIdx.x];
    }
}
