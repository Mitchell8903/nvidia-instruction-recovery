// task: Evaluate fitness of double chromosomes, where partial sums are reduced using cooperative groups.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* chromosome_data, float* fitness_scores) {
    const long long chromosome_size = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= chromosome_size) return;

    float partial_sum = 0.0f;
    for (long long i = 0; i < chromosome_size; ++i) {
        const char* chrom_ptr = &chromosome_data[i * sizeof(char)];
        // Evaluate fitness based on chromosome data
        partial_sum += static_cast<float>(*chrom_ptr);
    }

    __shared__ float shared_sums[256];
    int tid = threadIdx.x;
    shared_sums[tid] = partial_sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sums[tid] += shared_sums[tid + s];
        }
        __syncthreads(); // Divergent barrier
        if (tid == 0) {
            fitness_scores[blockIdx.x] = shared_sums[0];
        }
    }
}
