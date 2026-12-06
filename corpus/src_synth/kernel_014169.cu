// task: 1D forward Db6 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data(float): Input signal data
// bounds: N > 0, N % 2 == 0
// launch: gridDim.x = (N / blockDim.x + 1) * 2
extern "C" __global__ void kernel_entry(float* output_data, float* input_data, int N) {
    const long long idx = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    if (idx >= N) return;

    float a0 = input_data[idx];
    float a1 = input_data[idx + N / 2];

    __syncthreads(); // Removed to introduce race

    output_data[idx] = a0 + a1;
    output_data[idx + N] = a0 - a1;
}
