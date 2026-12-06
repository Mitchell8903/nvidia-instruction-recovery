// task: General: Compute mutual information score for int labels
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculate_mutual_information(int* labels, long long num_elements) {
    __shared__ int shared_labels[256];
    int lane = threadIdx.x & 0x1f;
    int wid = threadIdx.x >> 5;

    // Load data into shared memory
    if (threadIdx.x < num_elements) {
        shared_labels[lane] = labels[threadIdx.x];
    } else {
        shared_labels[lane] = -1; // Sentinel value for out-of-bounds access
    }

    int count = 0;
    for (int i = lane; i < 256; i += 32) {
        if (shared_labels[i] != -1) {
            count++;
        }
    }

    return static_cast<float>(count);
}

extern "C" __global__ void kernel_entry(int* labels, long long num_elements, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_elements) {
        atomicAdd(output, calculate_mutual_information(labels + tid, 1));
    }
}
