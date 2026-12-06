// task: Compute reflection vector (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input_dir, float *normal, float *output_reflection) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    // Load inputs with bounds checking
    float input[3];
    float norm[3];
    if (idx < 3) {
        input[idx] = __ldg(input_dir + idx);
        norm[idx] = __ldg(normal + idx);
    } else {
        return;
    }

    // Compute reflection vector
    float dot_product = input[0] * norm[0] + input[1] * norm[1] + input[2] * norm[2];
    output_reflection[idx] = 2.0f * dot_product * norm[idx] - input[idx];

    // Write back the result with bounds checking
    if (idx < 3) {
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicExch(output_reflection + idx, output_reflection[idx]);
        }
    } else {
        return;
    }
}
