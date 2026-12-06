// task: Brute-force k-NN search (k=2) for float descriptors (shared memory cache).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int query_count, int descriptor_count, const float* descriptors, float* distances, int* indices) {
    const int tid = threadIdx.x;
    const int qid = blockIdx.x * blockDim.x + threadIdx.x;

    if (qid >= query_count) return;

    const float* query_desc = descriptors + qid * descriptor_count;
    float min_dist1 = __FLT_MAX__;
    float min_dist2 = __FLT_MAX__;
    int min_index1 = -1;
    int min_index2 = -1;

    for (int i = tid; i < descriptor_count; i += blockDim.x) {
        const float* desc = descriptors + i * descriptor_count;
        float dist = 0.0f;
        for (int j = 0; j < descriptor_count; ++j) {
            float diff = query_desc[j] - desc[j];
            dist += diff * diff;
        }
        if (dist < min_dist1) {
            min_dist2 = min_dist1;
            min_index2 = min_index1;
            min_dist1 = dist;
            min_index1 = i;
        } else if (dist < min_dist2) {
            min_dist2 = dist;
            min_index2 = i;
        }
    }

    __shared__ float shared_distances[32];
    __shared__ int shared_indices[32];

    shared_distances[tid] = min_dist1;
    shared_indices[tid] = min_index1;
    if (tid < 16) {
        shared_distances[tid + 16] = min_dist2;
        shared_indices[tid + 16] = min_index2;
    }
    // Removed the __syncthreads() here to introduce a RAW race
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (shared_distances[tid] > shared_distances[tid + s]) {
                float t = shared_distances[tid];
                int it = shared_indices[tid];
                shared_distances[tid] = shared_distances[tid + s];
                shared_indices[tid] = shared_indices[tid + s];
                shared_distances[tid + s] = t;
                shared_indices[tid + s] = it;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        distances[qid * 2] = shared_distances[0];
        indices[qid * 2] = shared_indices[0];
        distances[qid * 2 + 1] = shared_distances[1];
        indices[qid * 2 + 1] = shared_indices[1];
    }
}
