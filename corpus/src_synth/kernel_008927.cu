// task: Batched calculation of Jaccard index for k-mer sets (float, MinHash comparison)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input set of MinHash signatures (float*), B: input set of MinHash signatures (float*), C: output Jaccard index results (float*), k: number of MinHash signatures per set (int), N: number of sets (int)
// bounds: A and B are valid pointers, C is a valid pointer to store the results, k > 0, N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int k, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float count = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (A[idx * k + i] == B[idx * k + i]) {
            count += 1.0f;
        }
    }

    C[idx] = count / k; // Removed __syncthreads()
}
