// task: Select parents based on age, favoring younger individuals.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in: input array of ages, data_out: output array of selected parent indices, N: number of individuals
// bounds: 0 <= index < N for all accesses
// launch: grid size >= (N+block_size-1)/block_size, block size > 0

__device__ int min_age(int a, int b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const int* data_in, int* data_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    int min_age_val = INT_MAX;
    int selected_index = -1;

    for (long long i = 0; i < N; ++i) {
        if (data_in[i] <= data_in[idx]) {
            if (data_in[i] < min_age_val || (data_in[i] == min_age_val && i < idx)) {
                min_age_val = data_in[i];
                selected_index = i + 1; // Out-of-bounds write
            }
        }
    }

    data_out[idx] = selected_index;
}
