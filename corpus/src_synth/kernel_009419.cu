// task: Calculate GC skew for a genomic window, `float` output.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_gc_skew [output array], h_window [input window data], w_size [window size]
// bounds: w_size <= blockDim.x * gridDim.x
// launch: 1 block per window, 1 thread per element in the window

__device__ float calculate_gc_skew(const char* h_window, int w_size) {
    float gc_count = 0.0f;
    for (int i = 0; i < w_size; ++i) {
        if (h_window[i] == 'G' || h_window[i] == 'C') {
            gc_count += 1.0f;
        }
    }
    return (gc_count / w_size);
}

extern "C" __global__ void kernel_entry(float* d_gc_skew, const char* h_window, int w_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < w_size) {
        d_gc_skew[idx] = calculate_gc_skew(h_window + idx, w_size);
    }
}
