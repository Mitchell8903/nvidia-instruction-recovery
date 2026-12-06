// task: Apply traffic signal control logic for adaptive signals (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n_signals: number of traffic signals (int)
// bounds: n_signals > 0
// launch: grid stride loop with threads per block >= n_signals

__device__ int next_signal(int current, int n_signals) {
    return (current + 1) % n_signals;
}

extern "C" __global__ void kernel_entry(int* signals, int n_signals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_signals) return;

    int current_signal = signals[idx];
    int next = next_signal(current_signal, n_signals);
    // Missing __syncthreads()
    signals[idx] = next;
}
