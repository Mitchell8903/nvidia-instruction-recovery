// task: Detect spread spectrum `float` watermark in 8x8 DCT domain using correlation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input: Input 8x8 DCT coefficients, char* watermark: Watermark pattern, int* result: Output correlation results
// bounds: input is 64 floats, watermark is 8 floats, result is 1 integer
// launch: grid size (1, 1), block size (8, 8)

__device__ float correlate(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* input, const char* watermark, int* result) {
    __shared__ float shared_input[64];
    __shared__ float shared_watermark[8];

    long long idx = threadIdx.y * 8 + threadIdx.x;

    // Load data into shared memory
    if (idx < 64) {
        shared_input[idx] = input[idx];
    }
    if (threadIdx.y < 8) {
        shared_watermark[threadIdx.y] = static_cast<float>(watermark[threadIdx.y]);
    }

    __syncthreads();

    // Compute correlation
    float local_result = 0.0f;
    for (int i = 0; i < 64; ++i) {
        local_result += correlate(shared_input[i], shared_watermark[i % 8]);
    }

    // Reduce results to global memory
    __syncthreads();
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 8) {
        result[0] = static_cast<int>(local_result); // Remove atomicAdd and make plain write
    }
}
