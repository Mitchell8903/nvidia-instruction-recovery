// task: Iterative merge sort for int key-double value pairs (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys - input array of int keys, values - input/output array of double values, n - number of elements
// bounds: 0 <= i < n for all accesses to keys[i], values[i]
// launch: grid-stride loop, block size must be a power of 2

extern "C" __global__ void kernel_entry(int* keys, double* values, int n) {
    extern __shared__ char shared[];
    int* s_keys = reinterpret_cast<int*>(shared);
    double* s_values = reinterpret_cast<double*>(shared + n * sizeof(int));

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        s_keys[tid] = keys[idx];
        s_values[tid] = values[idx];
    }
    __syncthreads();

    for (int stride = 1; stride < n; stride *= 2) {
        int s_idx = tid * 2 * stride;
        if (s_idx + stride < n && s_keys[s_idx] > s_keys[s_idx + stride]) {
            s_keys[tid] = s_keys[s_idx + stride];
            s_values[tid] = s_values[s_idx + stride];
            s_keys[s_idx + stride] = s_keys[tid];
            s_values[s_idx + stride] = s_values[tid];
        }
        __syncthreads();
    }

    if (idx < n) {
        keys[idx] = s_keys[tid];
        values[idx] = s_values[tid];
    }
}
