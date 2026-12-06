// task: Build a histogram of sampled float values (atomic increments).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* samples - input array of samples
// bounds: samples is at least size bins
// launch: 1D grid, 1D block with blockDim.x <= bins

extern "C" __global__ void kernel_entry(float* samples, int bin_count, int sample_count) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= sample_count) return;

    float value = samples[thread_id];
    int bin = static_cast<int>(value * bin_count);

    __shared__ int histogram[64]; // Assuming max 64 bins for simplicity
    if (threadIdx.x < bin_count) {
        histogram[threadIdx.x] = 0;
    }
    __syncthreads();

    if (bin >= 0 && bin < bin_count) {
        atomicAdd(&histogram[bin], 1);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < bin_count; ++i) {
            histogram[i] += histogram[i - 1];
        }
    }
    __syncthreads();

    if (bin >= 0 && bin < bin_count) {
        samples[thread_id] = static_cast<float>(histogram[bin]);
    }
}
