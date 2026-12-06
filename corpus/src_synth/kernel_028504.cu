// task: Apply PReLU activation to a float embedding vector with per-channel slopes
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   embeddings: input embedding vector, slopes: prelu slope per channel, output: output vector
// bounds: embeddings and output are of equal length, slopes is of the same length as the channels in embeddings
// launch: gridDim.x = (length + blockDim.x - 1) / blockDim.x

__device__ float prelu(float x, float alpha) {
    return x > 0 ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(float* embeddings, float* slopes, float* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    output[idx + 1] = prelu(embeddings[idx], slopes[idx]); // Out-of-bounds write
}
