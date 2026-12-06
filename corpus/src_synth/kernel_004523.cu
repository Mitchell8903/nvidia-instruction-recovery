// task: Find the N largest elements in an array of doubles (partial sort)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of doubles
// bounds: len - length of the input array, must be positive
// launch: 1D grid-stride loop with at least len threads

extern "C" __global__ void kernel_entry(double *data, int len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    double max_val = data[idx];
    long long max_idx = idx;

    for (long long j = idx + blockDim.x; j < len; j += blockDim.x) {
        if (data[j] > max_val) {
            max_val = data[j]; // WAW race here
            max_idx = j;
        }
    }

    __syncthreads();

    if (max_idx != idx) {
        double temp = data[idx];
        data[idx] = data[max_idx];
        data[max_idx] = temp;
    }
}
