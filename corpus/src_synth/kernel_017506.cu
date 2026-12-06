// task: Cooperative group reduction for finding maximum joint velocity (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    extern __shared__ float shared_data[];

    if (tid < n) {
        shared_data[tid] = input[tid];
    } else {
        shared_data[tid] = -INFINITY;
    }
    __syncthreads();

    for (int s = num_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] = fmaxf(shared_data[tid], shared_data[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = shared_data[0];
    }
}
