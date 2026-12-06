// task: Apply 80-channel linear filter bank to half power spectrum
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to half power spectrum (float), output: pointer to output data (float), filterBank: pointer to filter bank coefficients (float), numChannels: number of channels in the filter bank, spectrumSize: size of the half power spectrum
// bounds: input is non-empty, output and filterBank have sufficient space, numChannels <= 256, spectrumSize is a power of two
// launch: gridDim.x * blockDim.x >= numChannels, blockDim.x = power of two

__device__ float dotProduct(float* A, float* B, int size) {
    __shared__ float sA[256];
    __shared__ float sB[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        sA[tid] = A[i];
        sB[tid] = B[i];
    } else {
        sA[tid] = 0.0f;
        sB[tid] = 0.0f;
    }

    __syncthreads();

    float sum = 0.0f;
    for (int j = tid; j < size; j += blockDim.x) {
        sum += sA[j] * sB[j];
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* filterBank, int numChannels, int spectrumSize) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;

    if (channel < numChannels) {
        float result = 0.0f;
        for (int i = 0; i < spectrumSize; ++i) {
            result += input[i] * filterBank[channel * spectrumSize + i];
        }
        // Injected WAW data race here: multiple threads write to the same output address
        output[0] = result;  // Removed guard that serialised writes from multiple threads
    }
}
