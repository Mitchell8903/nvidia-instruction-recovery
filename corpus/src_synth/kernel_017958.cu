// task: Compute path acceleration profile using finite differences (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to float array of size N representing the input data
//         output_data - pointer to float array of size N representing the output data
// bounds: 0 <= i < N, where N is the length of the input and output arrays
// launch: grid-stride loop with block size 256

__device__ float finite_difference(float prev, float current, float next) {
    return (next - prev) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float prev = idx > 0 ? input_data[idx - 1] : 0.0f;
        float next = idx < N - 1 ? input_data[idx + 1] : input_data[idx];
        output_data[idx] = finite_difference(prev, input_data[idx], next);
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
