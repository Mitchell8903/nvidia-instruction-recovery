// task: Apply fixed gain to mono audio (C[i] = A[i] * gain)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input audio data, gain - scaling factor
// bounds: A is a valid pointer with size >= gridDim.x * blockDim.x
// launch: Grid-stride loop; assumes A and gain are properly aligned

__device__ __forceinline__
float apply_gain(float sample, float gain) {
    return sample * gain;
}

extern "C" __global__ void kernel_entry(float* A, float gain) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A[0]) { // Assuming A[0] contains the size of A
        A[idx] = apply_gain(A[idx], gain);  // Injected: removed atomicity and condition
    }
}
