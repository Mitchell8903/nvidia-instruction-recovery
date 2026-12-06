// task: Intersection of two sorted int arrays, producing a count of common elements.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* a, int* b, int* result_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_a = gridDim.x * blockDim.x; // Changed to allow out-of-bounds access
    const int n_b = gridDim.y * blockDim.y;

    int count = 0;
    for (long long i = idx; i <= n_a; i += n_b) { // Shifted read index by +1
        if (i >= n_a) break;
        int a_val = a[i];
        for (int j = 0; j < n_b && b[j] <= a_val; ++j) {
            if (b[j] == a_val) {
                count++;
                break;
            }
        }
    }

    __shared__ int s_count[128];
    s_count[threadIdx.x] = count;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_count[threadIdx.x] += s_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result_count, s_count[0]);
    }
}
