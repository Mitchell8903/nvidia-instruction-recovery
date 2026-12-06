// task: Compute 2D integral with PCG32 RNG, per-thread state, and `__shfl_sync` for warp-level reduction of float values, storing partials to a global array by warps.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: Input 2D array of floats, size is width * height
//         width: Width of the input array
//         height: Height of the input array
//         output: Output array to store partial integrals per warp
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x should be less than or equal to (width + 31) / 32 * (height + 31) / 32
extern "C" __global__ void kernel_entry(float* data, int width, int height, float* output) {
    const int warp_id = threadIdx.x / 32;
    const int thread_id_in_warp = threadIdx.x % 32;
    const int warp_size = 32;
    const long long global_index = (long long)blockIdx.y * width + blockIdx.x * warp_size + threadIdx.x;

    __shared__ float s_data[warp_size];
    if (global_index < width * height) {
        s_data[threadIdx.x] = data[global_index];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        s_data[threadIdx.x] += __shfl_sync(0xFFFFFFFF, s_data[threadIdx.x + offset], offset);
    }

    if (thread_id_in_warp == 0) {
        output[warp_id * blockDim.y + blockIdx.y] = s_data[1];  // OOB WRITE HERE
    }
}
