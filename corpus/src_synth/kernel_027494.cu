// task: Perform a multi-stage quantization for progressive image transmission (float, initial coarse pass)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input:  Pointer to the input float array
//         output: Pointer to the output quantized char array
//         width:  Width of the image
//         height: Height of the image
// bounds: width and height are positive integers
// launch: blockIdx.x * blockDim.x + threadIdx.x should not exceed width*height

extern "C" __global__ void kernel_entry(float* input, char* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < width * height) {
        float value = input[idx];
        char quantized = static_cast<char>(value * 127.0f); // Scale and cast to char
        output[idx] = quantized;
    }
}
