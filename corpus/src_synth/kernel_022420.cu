// task: Generate uniform random numbers for node selection (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float fast_rand(float seed) {
    return fmod(seed * 12345.6789f, 1.0f);
}

extern "C" __global__ void kernel_entry(float* output, int N, int num_samples) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    float seed = global_id;

    for (int i = 0; i < num_samples; ++i) {
        int index = fast_rand(seed) * N + 1; // oob read
        output[i] = static_cast<float>(index);
        seed += 12345.6789f;
    }
}
