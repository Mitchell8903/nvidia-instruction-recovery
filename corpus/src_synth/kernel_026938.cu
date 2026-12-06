// task: Extract spread spectrum `float` watermark using inverse multiplication and correlation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array
//         watermark  - pointer to watermark array
//         output     - pointer to output array
// bounds: input_data is at least length N, watermark is at least length M, output is at least length N
// launch: grid size = ceil(N/M), block size = M

extern "C" __global__ void kernel_entry(float* input_data, float* watermark, float* output) {
    const int N = 1024; // Example value for demonstration, replace with actual N
    const int M = 64;   // Example value for demonstration, replace with actual M

    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    __shared__ float local_watermark[M];
    if (threadIdx.x < M) {
        local_watermark[threadIdx.x] = watermark[threadIdx.x];
    }
    __syncthreads();

    output[tid] = 0.0f; // Remove the atomicAdd and replace with a plain non-atomic write
    for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
        output[tid] += input_data[i] * local_watermark[i % M]; // Cause two or more threads to unconditionally write different values to the same address
    }
}
