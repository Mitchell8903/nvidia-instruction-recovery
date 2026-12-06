// task: Perform partially mapped crossover (PMX) for permutation-based int chromosomes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: parent 1 chromosome, p2: parent 2 chromosome, c: child chromosome, n: size of chromosomes
// bounds: 0 <= p1[i], p2[i], c[i] < n for all i; n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* p1, int* p2, int* c, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Initialize child with parent 1
        c[idx] = p1[idx];
        __syncthreads();

        // Perform PMX crossover
        for (long long j = idx; j < n; j += blockDim.x * gridDim.x) { // Remove the block stride to allow concurrent writes
            if (p2[j] == p1[idx]) {
                int temp = p1[idx];
                p1[idx] = p2[j];
                p2[j] = temp;
                __syncthreads();
            }
        }

        // Find and fix cycles
        for (long long j = idx; j < n; j += blockDim.x * gridDim.x) { // Remove the block stride to allow concurrent writes
            if (p1[j] == c[idx]) {
                int k = p2[idx];
                while (k != c[idx]) {
                    int temp = p1[idx];
                    p1[idx] = p2[k];
                    p2[k] = temp;
                    __syncthreads();
                    k = p2[idx];
                }
            }
        }

        // Finalize child
        c[idx] = p1[idx];
    }
}
