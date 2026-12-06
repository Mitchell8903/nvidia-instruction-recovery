// task: Identify candidate illegal float edges in a global list
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (float)
//         output_data: pointer to output data (char)
// bounds: input_data length is N, N > 0
// launch: grid-stride loop over all elements in input_data

__device__ __forceinline__ bool is_likely_illegal_edge(float value) {
    return (value < -1.0f) || (value > 1.0f);
}

extern "C" __global__ void kernel_entry(const float* input_data, char* output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    char result = is_likely_illegal_edge(input_data[idx]) ? 1 : 0;
    output_data[idx] = result;

    __syncthreads();
}
