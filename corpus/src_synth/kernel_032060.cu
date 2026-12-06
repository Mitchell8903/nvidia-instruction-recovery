// task: Compute the cumulative queue length at traffic signals (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_queue_lengths: input array of queue lengths at each signal (int)
//         num_signals: number of traffic signals (int)
// bounds: none
// launch: grid stride loop, num_signals <= 1024 * blockDim.x

extern "C" __global__ void kernel_entry(const int* in_queue_lengths, int* out_cumulative_length, int num_signals) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_signals)) {
        return;
    }
    
    out_cumulative_length[idx] = 0;
    for (int i = 0; i <= idx; ++i) {
        out_cumulative_length[idx] += in_queue_lengths[i];
    }
}
