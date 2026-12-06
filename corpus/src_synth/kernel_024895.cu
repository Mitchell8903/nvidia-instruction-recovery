// task: Compute R-squared for `int8` quantized model (float reference, double accumulation).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ref_data: float pointer to the reference data array
//         quant_data: int8_t pointer to the quantized data array
//         N: size of the arrays (number of elements)
// bounds: N > 0, ref_data and quant_data are valid pointers
// launch: grid size: (N+255)/256, block size: min(256, N)

extern "C" __global__ void kernel_entry(float* ref_data, int8_t* quant_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Convert quantized value back to float
    float quant_value = static_cast<float>(quant_data[idx + 1]) / 127.0f; // Out-of-bounds read

    __syncthreads();

    // Compute R-squared requires accumulation, which should be done on the host
}
