// task: Quantize DWT coefficients with dead-zone and threshold (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input DWT coefficients (float), out: output quantized coefficients (float), deadZone: float, threshold: float
// bounds: data and out have the same size, gridDim.x * blockDim.x == number of elements in data
// launch: at least one block per element

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* data, float* out, float deadZone, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float coeff = data[idx];
    float absCoeff = fabsf(coeff);
    if (absCoeff <= deadZone) {
        out[idx] = 0.0f;
    } else if (absCoeff > threshold) {
        atomicExch(out + idx, copysignf(threshold, coeff));
    } else {
        atomicExch(out + idx, coeff);
    }
}
