// task: Compact inactive ray list into a new buffer (int ray_active_flags, shared memory prefix sum).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ray_active_flags - input array of active flags for rays
// bounds: size is a positive integer
// launch: grid-stride loop with size threads per block

extern "C" __global__ void kernel_entry(int* ray_active_flags, int* output_buffer, const int size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= static_cast<long long>(size)) {
        return;
    }

    // Perform a prefix sum to determine the position in the output buffer
    __shared__ int shared_prefix_sum[256];
    int local_sum = ray_active_flags[index];
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            local_sum += ray_active_flags[index + stride]; // Original line
        }
        __syncthreads();
    }

    shared_prefix_sum[threadIdx.x] = local_sum;
    for (int i = 1; i < blockDim.x; i <<= 1) {
        __syncthreads();
        if (threadIdx.x >= i) {
            shared_prefix_sum[threadIdx.x] += shared_prefix_sum[threadIdx.x - i]; // Original line
        }
    }
    __syncthreads();

    output_buffer[index] = shared_prefix_sum[blockDim.x - 1];
}
