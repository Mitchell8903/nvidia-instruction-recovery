// task: Bandpass filter 1D (IIR) on trace, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_trace: [input signal], output_trace: [output signal], alpha: [filter coefficient], beta: [filter coefficient]
// bounds: input_trace and output_trace are of length N, where N is a power of 2. alpha and beta are floats.
// launch: threadsPerBlock should be 32 or less

extern "C" __global__ void kernel_entry(float* input_trace, float* output_trace, float alpha, float beta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    // Shared memory for input and output values
    __shared__ float shared_input[32];
    __shared__ float shared_output[32];

    // Load input values into shared memory
    if (idx < N) {
        shared_input[threadIdx.x] = input_trace[idx];
    }

    // Initialize output value in shared memory
    float output_value = 0.0f;
    if (threadIdx.x == 0) {
        output_value = 0.0f; // Initial condition
    }

    // Bandpass filter calculation using IIR
    for (int i = 0; i < blockDim.x; ++i) {
        int input_idx = idx - blockDim.x * i;
        if (input_idx >= 0 && input_idx < N) {
            output_value = alpha * shared_input[i] + beta * output_value;
        }
    }

    // Store output value in global memory
    __syncthreads();
    if (idx < N) {
        output_trace[idx] = output_value;
    }
}
