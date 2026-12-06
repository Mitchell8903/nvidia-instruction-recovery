// task: Trace header copy for a batch of traces, integer types
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   traces_in: input buffer of traces, traces_out: output buffer of traces, num_traces: number of traces to process
// bounds: num_traces > 0, traces_in and traces_out are aligned to cache line size
// launch: block_size must be a power of two for efficient shared memory usage

extern "C" __global__ void kernel_entry(char* traces_in, char* traces_out, int num_traces) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    for (long long i = bid * static_cast<long long>(stride) + tid; i < static_cast<long long>(num_traces); i += static_cast<long long>(stride)) {
        char value = traces_in[i]; // Read
        __syncthreads(); // Missing barrier here
        traces_out[i] = value; // Write
    }
}
