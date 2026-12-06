// task: Apply RMS Normalization to a float embedding vector (x_i = x_i / sqrt(mean(x_j^2)))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, int num_embeddings) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    float sum_of_squares = 0.0f;
    #pragma unroll
    for (int j = 0; j <= num_embeddings; ++j) { // Injected out-of-bounds read here
        const float x_j = embeddings[j];
        sum_of_squares += x_j * x_j;
    }

    __shared__ float shared_sum[256]; // Assuming blockDim.x <= 256
    int tid = threadIdx.x;
    shared_sum[tid] = sum_of_squares;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean_of_squares = shared_sum[0] / num_embeddings;
        embeddings[idx] /= sqrt(mean_of_squares);
    }
}
