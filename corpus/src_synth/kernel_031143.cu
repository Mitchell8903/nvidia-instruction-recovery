// task: Extract specific trace headers (e.g. shot/receiver IDs) to a separate array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_trace_header: input trace header array, out_trace_header: output trace header array, num_traces: number of traces
// bounds: 0 <= i < num_traces for valid indices
// launch: grid-stride loop, each block handles multiple traces

__device__ int get_shot_id(char* in_trace_header, long long trace_idx) {
    return static_cast<int>(in_trace_header[trace_idx * sizeof(char)]);
}

__device__ int get_receiver_id(char* in_trace_header, long long trace_idx) {
    return static_cast<int>(in_trace_header[(trace_idx + 1) * sizeof(char)]); // out-of-bounds read here
}

extern "C" __global__ void kernel_entry(char* in_trace_header, char* out_shot_ids, char* out_receiver_ids, long long num_traces) {
    long long thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    for (long long trace_idx = thread_idx; trace_idx < num_traces; trace_idx += stride) {
        int shot_id = get_shot_id(in_trace_header, trace_idx);
        int receiver_id = get_receiver_id(in_trace_header, trace_idx);

        out_shot_ids[trace_idx] = static_cast<char>(shot_id);
        out_receiver_ids[trace_idx] = static_cast<char>(receiver_id);
    }
}
