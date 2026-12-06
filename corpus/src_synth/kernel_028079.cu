// task: Spatialization with simplified HRTF using 2-tap delays and gain (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output(float*): Pointer to the output buffer
// bounds: output size is at least max(x, y)
// launch: gridDim.x * blockDim.x >= x, gridDim.y * blockDim.y >= y
extern "C" __global__ void kernel_entry(float* output, int x, int y) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int global_x = bx * blockDim.x + tx;
    int global_y = by * blockDim.y + ty;

    if (global_x >= x || global_y >= y) {
        return;
    }

    float hrtf_left = 0.5f; // Example HRTF value
    float hrtf_right = -0.5f; // Example HRTF value

    long long idx_left = global_x * (long long)y + global_y;
    long long idx_right = idx_left + y;

    __shared__ float shared_output[16][16];
    shared_output[ty][tx] = 0.0f;

    if (global_x > 0 && global_y > 0) {
        atomicAdd(&shared_output[ty][tx], hrtf_left * output[idx_left - y - 1]);
    }
    if (global_x > 0 && global_y < y - 1) {
        atomicAdd(&shared_output[ty][tx], hrtf_right * output[idx_right + y + 1]);
    }

    __syncthreads();

    if (global_x >= x || global_y >= y) {
        return;
    }

    shared_output[ty][tx] = 0.5f * shared_output[ty][tx];
}
