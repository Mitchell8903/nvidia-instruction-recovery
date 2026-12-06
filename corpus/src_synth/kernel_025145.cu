// task: Spectral: Calculate cosine similarity for graph construction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vec1: float pointer to first vector
//         vec2: float pointer to second vector
//         size: int number of elements in each vector
// bounds: size > 0, vec1 and vec2 are valid pointers for at least 'size' floats
// launch: grid stride loop, block size must be power of 2

__device__ float dotProduct(float* vec1, float* vec2, int size) {
    __shared__ float s_vec1[32];
    __shared__ float s_vec2[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float p1 = 0.0f, p2 = 0.0f;
    if (i < size) {
        p1 = vec1[i];
        p2 = vec2[i];
    }
    s_vec1[tid] = p1;
    s_vec2[tid] = p2;
    // Missing __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_vec1[tid] += s_vec1[tid + s];
            s_vec2[tid] += s_vec2[tid + s];
        }
        __syncthreads();
    }

    return s_vec1[0] * s_vec2[0];
}

__device__ float magnitude(float* vec, int size) {
    __shared__ float s_vec[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float p = 0.0f;
    if (i < size) {
        p = vec[i];
    }
    s_vec[tid] = p * p;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_vec[tid] += s_vec[tid + s];
        }
        __syncthreads();
    }

    return sqrtf(s_vec[0]);
}

extern "C" __global__ void kernel_entry(float* vec1, float* vec2, float* result, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        float dot = dotProduct(vec1, vec2, size);
        float mag1 = magnitude(vec1, size);
        float mag2 = magnitude(vec2, size);

        if (mag1 != 0.0f && mag2 != 0.0f) {
            result[i] = dot / (mag1 * mag2);
        } else {
            result[i] = 0.0f;
        }
    }
}
