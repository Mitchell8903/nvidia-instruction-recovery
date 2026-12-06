// task: Hierarchical: Update distance matrix after average linkage merge for float data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_dist: input/output distance matrix, n: number of elements
// bounds: n > 0
// launch: (n/32+1) x 32
extern "C" __global__ void kernel_entry(float* d_dist, int n) {
    __shared__ float shared_dist[1024];

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Initialize shared memory with large values to avoid reading uninitialized
    shared_dist[threadIdx.x] = 1e9f;
    __syncthreads();

    if (i < n - 1) {
        long long j = i + 1;
        while (j <= n) { // Change i < n - 1 to i <= n
            if (d_dist[i * n + j] < shared_dist[threadIdx.x]) {
                shared_dist[threadIdx.x] = d_dist[i * n + j];
            }
            if (d_dist[j * n + i] < shared_dist[threadIdx.x]) {
                shared_dist[threadIdx.x] = d_dist[j * n + i];
            }
            __syncthreads();
            j += blockDim.x;
        }
    }

    // Write back to global memory
    long long idx = i * n + i;
    while (idx < n * n) {
        if (d_dist[idx] > shared_dist[threadIdx.x]) {
            d_dist[idx] = shared_dist[threadIdx.x];
        }
        __syncthreads();
        idx += blockDim.x * n;
    }

    __syncthreads();
}
