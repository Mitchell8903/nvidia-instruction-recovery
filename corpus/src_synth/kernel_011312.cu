// task: Block-level merge of int32 array with a small sorted int32 auxiliary array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   `out`: output array to be merged, `in`: input auxiliary array, `N`: size of out, `M`: size of in
// bounds: 0 <= N, M <= 1024
// launch: grid stride loop with shared memory for merging

extern "C" __global__ void kernel_entry(int* out, const int* in, int N, int M) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int tnum = blockDim.x;

    extern __shared__ int s_in[];

    // Load data into shared memory
    if (tid < M) {
        s_in[tid] = in[tid];
    } else {
        s_in[tid] = 2147483647; // INT_MAX for sentinel value
    }
    __syncthreads();

    int index = bid * tnum + tid;
    int s_index = tid;
    int count = 0;

    while (index < N && s_index <= M) { // Change from if (s_index < M) to if (s_index <= M)
        if (out[index] <= s_in[s_index]) {
            out[index + count] = out[index];
            index += tnum;
        } else {
            out[index + count] = s_in[s_index];
            s_index++;
        }
        count++;
    }

    // Copy remaining elements from in to out
    while (s_index < M) {
        out[index + count] = s_in[s_index];
        s_index++;
        count++;
    }

    // Fill rest of out with 0s if necessary
    while (index < N) {
        out[index + count] = 0;
        index += tnum;
    }
}
