// task: Perform float bubble-net attacking mechanism (combined shrinking and spiral)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: grid width, height: grid height
// bounds: width > 0, height > 0
// launch: width x height
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared[16][16];
    const int s_idx = threadIdx.x % 16;
    const int s_idy = threadIdx.y % 16;

    long long global_idx = static_cast<long long>(idy) * width + idx;
    shared[s_idy][s_idx] = in[global_idx]; // Removed if (threadIdx.x == 0)

    __syncthreads();

    float temp = shared[s_idy][s_idx];
    if (idx > 0 && idy > 0) {
        if (temp < shared[s_idy - 1][s_idx]) { // WAW race introduced here
            temp = shared[s_idy - 1][s_idx];
            global_idx -= width;
        }
        if (temp < shared[s_idy][s_idx - 1]) { // WAW race introduced here
            temp = shared[s_idy][s_idx - 1];
        }
    }

    out[global_idx] = temp; // Non-atomic write, no atomic operation
}
