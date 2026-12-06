// task: Pad a trace with zeros to a new length, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* trace, float* padded_trace, int trace_len, int new_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= new_len) return;

    if (idx < trace_len) {
        padded_trace[idx] = trace[idx];
    }
    
    __syncthreads(); // Missing barrier here
    
    padded_trace[idx] = 0.0f; // Swap the order of read and write
}
