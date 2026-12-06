// task: 1D forward Db4 DWT with dynamic shared memory for filters (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    extern __shared__ float shared_filter[];
    float filter[4] = {1.0f / 8.0f, 3.0f / 8.0f, 3.0f / 8.0f, 1.0f / 8.0f};
    for (int i = 0; i < 4; ++i) {
        shared_filter[i] = filter[i];
    }
    __syncthreads();

    float sum = 0.0f;
    if (threadIdx.x < N - idx) {  // Introduce barrier divergence
        for (int k = -3; k <= 0; ++k) {
            int j = idx + k;
            if (j >= 0 && j < N) {
                sum += shared_filter[k + 3] * input[j];
            }
        }
    }
    output[idx] = sum;
}
