// task: Compute average waiting time at traffic signals (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int num_signals) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_signals) return;

    long long total_wait_time = 0;
    for (int i = 0; i <= num_signals; ++i) { // out-of-bounds write
        total_wait_time += static_cast<long long>(input[i]);
    }
    __syncthreads();

    float average_wait_time = static_cast<float>(total_wait_time) / num_signals;

    output[tid] = average_wait_time;
}
