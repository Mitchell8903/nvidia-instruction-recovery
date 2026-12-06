// task: Calculate the signal-to-noise ratio using a robust median estimator (float, sliding window)
// injection_type: safe

#include <cuda_runtime.h>

// args:   signal: input signal array of floats, [signal_size]
// bounds: signal_size > 0
// launch: grid-stride loop with block size up to 256

__device__ float median(float* data, int count) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    if (tid < count) {
        shared_data[tid] = data[tid];
    }
    __syncthreads();
    
    for (int s = 1; s < count; s *= 2) {
        if (tid % (2 * s) == 0 && tid + s < count) {
            shared_data[tid] = fminf(shared_data[tid], shared_data[tid + s]);
        }
        __syncthreads();
    }
    
    return shared_data[0];
}

extern "C" __global__ void kernel_entry(float* signal, float* snr, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x && idx >= window_size / 2 && idx < gridDim.x * blockDim.x - window_size / 2) {
        float sum = 0.0f;
        for (int i = -window_size / 2; i <= window_size / 2; ++i) {
            sum += signal[idx + i];
        }
        float mean = sum / window_size;
        
        float min_val = median(&signal[idx - window_size / 2], window_size);
        float max_val = median(&signal[idx - window_size / 2], window_size);
        
        snr[idx] = mean / (max_val - min_val);
    }
}
