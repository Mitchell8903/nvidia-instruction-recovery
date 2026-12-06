// task: Cross-entropy loss calculation (float, log-softmax, reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pred[0]: logits, label[1]: labels, n[2]: number of elements
// bounds: 0 <= pred[i] <= inf for all i; 0 <= label[i] < n for all i
// launch: 1 block with grid size equal to n/threadsPerBlock

extern "C" __global__ void kernel_entry(float* pred, float* label, int* n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *n) return;

    const float eps = 1e-8f; // Small value to avoid log(0)
    float sum = -log(pred[idx] + eps);
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Inject WAW data race by replacing atomicAdd with a plain write
    sum = shared_sum[0]; // Remove if (threadIdx.x == 0)
}
