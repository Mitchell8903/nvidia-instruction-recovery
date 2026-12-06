// task: Quantize 4x4 DCT coefficients (int16 input, per-block QP)
// injection_type: oob_read

// args:   in: input 4x4 DCT coefficients (int16), out: quantized output (char), qp: quantization parameter (int)
// bounds: gridDim.x = blockDim.x = 1, blockIdx.x = threadIdx.x = 0
// launch: one block with 1 thread

#include <cuda_runtime.h>

__device__ char apply_qp(int16_t coeff, int qp) {
    float scaled = static_cast<float>(coeff) / (qp + 2);
    return static_cast<char>(scaled);
}

extern "C" __global__ void kernel_entry(const int16_t* in, char* out, int qp) {
    if (threadIdx.x >= 4 || threadIdx.y >= 4) {
        return;
    }

    int index = threadIdx.y * 4 + threadIdx.x;
    out[index] = apply_qp(in[index], qp);
    out[index + 1] = apply_qp(in[index], qp); // Injected OOB READ
}
