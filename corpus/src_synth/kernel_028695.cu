// task: Batched scattering of float embedding values to non-contiguous segments
// injection_type: safe

#include <cuda_runtime.h>

// args:   embeddings [input]: float values to scatter; ids [input]: segment IDs; output [output]: accumulated values; num_embeddings [input]: number of elements in embeddings; max_segments [input]: maximum number of segments
// bounds: 0 <= ids[i] < max_segments for all i, 0 <= i < num_embeddings
// launch: grid-stride loop over embeddings

__device__ float reduce_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* embeddings, const int* ids, float* output, size_t num_embeddings, size_t max_segments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    int segment_id = ids[idx];
    float value = embeddings[idx];

    // bounds check for segment_id
    if (segment_id < 0 || segment_id >= max_segments) return;

    __shared__ float s_values[256]; // adjust size as needed
    s_values[threadIdx.x] = 0.0f;
    __syncthreads();

    atomicAdd(&s_values[threadIdx.x], value);
    __syncthreads();

    if (threadIdx.x == 0) {
        output[segment_id] += reduce_add(s_values[0], reduce_add(s_values[1], reduce_add(s_values[2], s_values[3])));
    }
}
