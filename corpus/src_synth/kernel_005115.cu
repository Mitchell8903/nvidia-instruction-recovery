// task: Search `float` array for first element where `A[i] * A[i+1] > K`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input float array, N - number of elements in A, K - threshold value
// bounds: N >= 2, K is a valid float
// launch: grid stride loop with implicit bounds check
extern "C" __global__ void kernel_entry(float *A, int N, float K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop to avoid bank conflicts and redundant calculations
    for (int i = idx; i < N - 1; i += gridDim.x * blockDim.x) {
        if (A[i] * A[i + 1] > K) {
            // Write the index of the first element that satisfies the condition
            // to global memory or use a reduction mechanism to find the minimum index.
            // For simplicity, we'll just store it in shared memory and synchronize.
            __shared__ int first_idx;
            if (threadIdx.x == 0) {
                first_idx = i;
            }
            
            // Write the result from one thread to global memory
            if (threadIdx.x == 0) {
                A[0] = static_cast<float>(first_idx);
            }
            break; // Exit loop early after finding the first element
        }
    }
}
