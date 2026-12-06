// task: Apply Weight Normalization to a float embedding vector (g * w / norm(w))
// injection_type: divergent_thread

// args:   embed: input embedding vector, scale: weight normalization scale, norm: precomputed norm of the embedding vector
// bounds: gridDim.x * blockDim.x >= number of elements in embed
// launch: 1 block per element, linear indexing

extern "C" __global__ void kernel_entry(float* embed, float scale, float norm) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        embed[index] = scale * embed[index] / norm;
    }
}
