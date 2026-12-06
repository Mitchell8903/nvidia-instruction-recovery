// task: Downmix 5.1 surround to stereo (float, weighted sum)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in[3]: input 5.1 channels as float arrays
// bounds: grid.x * blockDim.x = number of samples, each thread processes one sample
// launch: (num_samples + blockDim.x - 1) / blockDim.x

__device__ __forceinline__ float lerp(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(
    const float* in[3],
    float* out,
    float weight_front,
    float weight_back,
    float weight_side_left,
    float weight_side_right
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    float front = lerp(in[0][index], in[1][index], weight_front);
    float back = lerp(in[2][index], in[3][index], weight_back);
    float side_left = lerp(in[4][index], in[5][index], weight_side_left);

    if (threadIdx.x < 4) {
        float side_right = lerp(in[4][index], in[5][index], weight_side_right);
        out[index] = front + back + side_left + side_right;
    } else {
        out[index] = front + back + side_left;
    }

    __syncthreads();  // Introduce barrier divergence here
}
