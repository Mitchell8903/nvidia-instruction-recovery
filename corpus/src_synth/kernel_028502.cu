// task: Apply Hard Sigmoid activation to a float embedding vector (clamp((x*scale+bias),0,1))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input embedding vector, scale - scaling factor, bias - bias term
// bounds: x has dimensions [blockDim.x * gridDim.x]
// launch: (N+255)/256

__device__ float hard_sigmoid(float x, float scale, float bias) {
    return fminf(fmaxf(x * scale + bias, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, float scale, float bias) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Injected WAW data race vulnerability
        output[idx] = hard_sigmoid(input[idx], scale, bias);
    }
}
