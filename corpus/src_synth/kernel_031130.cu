// task: Apply Common Midpoint (CMP) stack, double precision, pre-sorted traces
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input traces, out_data: output CMP stack, n_traces: number of traces, trace_length: length of each trace
// bounds: n_traces > 0, trace_length > 0
// launch: gridDim.x * blockDim.x >= n_traces

__device__ double getTraceValue(double* data, int index) {
    return data[index];
}

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int* trace_indices, int n_traces, int trace_length) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_traces) return;

    for (int i = 0; i <= trace_length; ++i) { // Change from < to <=
        out_data[tid * trace_length + i] += getTraceValue(in_data, trace_indices[tid] * trace_length + i); // Shift index by +1
    }
}
