// task: Apply an exponential moving average filter to chromatograms (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input data (float), size: number of elements, alpha: smoothing factor (float)
// bounds: size > 0, alpha between 0 and 1
// launch: grid-stride loop

__device__ float exponentialMovingAverage(float* input, int size, float alpha) {
    extern __shared__ float shared[];
    int idx = threadIdx.x;
    if (idx >= size) return 0.0f;

    shared[idx] = input[idx];
    __syncthreads();

    for (int i = 1; i < size; ++i) {
        shared[idx] = alpha * shared[idx] + (1.0f - alpha) * shared[(idx + i) % size];
    }
    return shared[idx];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = exponentialMovingAverage(input + idx, size - idx, alpha);
}
