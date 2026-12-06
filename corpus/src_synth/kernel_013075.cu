// task: Matrix element-wise minimum with shared memory caching for one input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input matrix (float), n: number of rows, m: number of columns
// bounds: 0 <= i < n, 0 <= j < m
// launch: at least one block per row

extern "C" __global__ void kernel_entry(float* input, int n, int m) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx_global = static_cast<long long>(bid) * m + tid;

    // Initialize shared memory
    __shared__ float s_data[256];
    if (tid < m) {
        s_data[tid] = input[idx_global];  // Original line
    }
    __syncthreads();

    // Perform element-wise minimum using shared memory
    for (int offset = m / 2; offset > 0; offset /= 2) {
        if (tid < offset && tid + offset <= m) {  // Changed to <= instead of <
            s_data[tid] = fminf(s_data[tid], s_data[tid + offset]);
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        input[idx_global] = s_data[0];
    }
}
