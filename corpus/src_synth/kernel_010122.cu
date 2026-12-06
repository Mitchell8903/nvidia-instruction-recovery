// task: Generate a histogram (int) of portfolio P&L values using atomicAdd to bins in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* hist - output histogram, size 256
// bounds: hist is at least 256 elements
// launch: gridDim.x * blockDim.x >= max(P&L values)
extern "C" __global__ void kernel_entry(int* d_hist, const float* d_pnl) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Assuming max P&L value is less than 1024
        int bin = static_cast<int>(d_pnl[idx]);
        atomicAdd(&d_hist[bin], 1);
    }
}
