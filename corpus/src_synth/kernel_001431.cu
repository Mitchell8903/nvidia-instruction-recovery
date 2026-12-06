// task: Quantize a tensor to a specific scale and zero-point (float32 to int8).
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputTensor: input float32 tensor, quantizedOutput: output int8 tensor, 
//         scale: quantization scale, zeroPoint: quantization zero-point, size: number of elements in the tensor
// bounds: inputTensor and quantizedOutput are at least 'size' elements long. scale and zeroPoint are scalar values.
// launch: gridDim.x * blockDim.x should be >= size

extern "C" __global__ void kernel_entry(const float* inputTensor, char* quantizedOutput, const float* scale, const char* zeroPoint, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Quantize the value
    float val = inputTensor[idx];
    int8_t qval = static_cast<int8_t>(val / scale[0] + zeroPoint[0]);

    // Clamp the value to valid range for int8
    qval = max(qval, static_cast<int8_t>(-128));
    qval = min(qval, static_cast<int8_t>(127));

    // Store the quantized value
    quantizedOutput[idx] = qval;
}
