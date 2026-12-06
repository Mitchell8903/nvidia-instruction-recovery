// task: ORB descriptor computation (brief patterns, int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   descriptors: input descriptors of type char, size (num_descriptors * 32)
// bounds: num_descriptors > 0, each descriptor has exactly 32 elements
// launch: gridDim.x = ceil(num_descriptors / blockDim.x), blockDim.x <= 256

__device__ int8_t hamming_distance(const char* a, const char* b) {
    unsigned int distance = 0;
    for (int i = 0; i < 32; ++i) {
        distance += __popc(a[i] ^ b[i]);
    }
    return (int8_t)distance;
}

extern "C" __global__ void kernel_entry(char* descriptors, const char* query_descriptor, int8_t* distances, int num_descriptors) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_descriptors) return;

    // Remove the synchronization barrier
    distances[global_idx] = hamming_distance(query_descriptor, &descriptors[global_idx * 32]);
}
