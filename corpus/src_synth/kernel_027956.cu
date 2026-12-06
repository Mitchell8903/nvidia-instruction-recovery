// task: Real-time pitch detection using autocorrelation (float, shared memory for lag)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: [in] Input audio signal, float array
// bounds: input_signal_size > 0, block size is power of two
// launch: grid-stride loop with block size equal to the max allowed lag plus one

__device__ float autocorrelation(float* signal, int index, int lag) {
    if (index <= lag) { // Change '<' to '<=' to introduce out-of-bounds read
        return signal[index - lag] * signal[index];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(const float* input_signal, float* output_acorr, int input_signal_size, int max_lag) {
    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index < input_signal_size) {
        shared_data[tid] = input_signal[global_index];
    } else {
        shared_data[tid] = 0.0f;
    }

    __syncthreads();

    float sum = 0.0f;
    for (int lag = 0; lag <= max_lag; ++lag) {
        sum += autocorrelation(shared_data, tid, lag);
    }

    if (global_index < input_signal_size) {
        output_acorr[global_index] = sum / (input_signal_size - max_lag + global_index);
    }
}
