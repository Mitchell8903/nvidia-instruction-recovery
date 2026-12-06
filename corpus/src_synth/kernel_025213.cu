// task: General: Compute homogeneity score for int labels
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* scores, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    int label = labels[idx];
    __shared__ int shared_labels[256];

    // Load data into shared memory
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;
    shared_labels[lane] = label;  // Injection point: remove bounds check

    __syncthreads();

    // Reduce to find the most frequent label in the block
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (lane < s) {
            int otherLabel = shared_labels[lane + s];
            if (label == otherLabel) {
                ++shared_labels[lane];
            }
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (wid == 0) {
        scores[blockIdx.x] = shared_labels[0];
    }
}
