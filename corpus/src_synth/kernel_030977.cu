// task: Compute instantaneous frequency for a trace (time derivative of phase), single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *trace_phase - input phase trace
// bounds: trace_size > 1, block size > 0
// launch: grid stride loop with bounds check

__device__ float compute_frequency(float prev_phase, float curr_phase) {
    return (curr_phase - prev_phase) / 2.0f; // Using central difference for simplicity
}

extern "C" __global__ void kernel_entry(float *trace_phase, float *trace_freq, long long trace_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx > 0 && idx < trace_size - 1) { // Removed bounds check
        float prev_phase = trace_phase[idx - 1];
        float curr_phase = trace_phase[idx];
        float next_phase = trace_phase[idx + 1];
        
        float freq = compute_frequency(prev_phase, next_phase);
        trace_freq[idx] = freq;
    }
}
