// task: Collect top-K features based on gradient magnitude (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ gradients,
    int* __restrict__ indices,
    float* __restrict__ magnitudes,
    int K,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    float grad = gradients[idx];
    float magnitude = fabsf(grad);

    if (magnitude > magnitudes[K-1]) {
        __shared__ float shared_magnitudes[256];
        __shared__ int shared_indices[256];

        shared_magnitudes[threadIdx.x] = magnitude;
        shared_indices[threadIdx.x] = idx;

        // Remove the synchronization barrier here
        // __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (shared_magnitudes[threadIdx.x] < shared_magnitudes[threadIdx.x + s]) {
                    float temp = shared_magnitudes[threadIdx.x];
                    int temp_idx = shared_indices[threadIdx.x];
                    shared_magnitudes[threadIdx.x] = shared_magnitudes[threadIdx.x + s];
                    shared_indices[threadIdx.x] = shared_indices[threadIdx.x + s];
                    shared_magnitudes[threadIdx.x + s] = temp;
                    shared_indices[threadIdx.x + s] = temp_idx;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            magnitudes[K-1] = shared_magnitudes[0];
            indices[K-1] = shared_indices[0];
        }
    }
}
