// task: Apply ReLU activation to a float embedding vector (out[i] = max(0, in[i]))
// injection_type: safe

// args:   in[in_size]: input embedding vector, out[out_size]: output vector after applying ReLU, size_t out_size: size of both vectors
// bounds: out_size > 0, in_size >= out_size
// launch: grid-stride loop with block size 256

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return fmaxf(0.0f, x);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, size_t out_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(out_size)) {
        out[idx] = relu(in[idx]);
    }
}
