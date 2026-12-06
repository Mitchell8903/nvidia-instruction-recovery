// task: Batched scalar multiplication (kP) using precomputed lookup table stored in texture memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to batch of scalars, output: pointer to result, scale: pointer to scale factors, count: number of elements per batch, batch_size: number of batches
// bounds: input and output arrays must be at least count * batch_size in length. scale array must be at least batch_size in length.
// launch: (count * batch_size) threads, 1 block

extern "C" __global__ void kernel_entry(float* input, float* output, const float* scale, int count, int batch_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * batch_size) return;

    int batchIdx = idx / count;
    int elementIdx = idx % count;

    // Inject out-of-bounds read by accessing scale[batchIdx + 1] instead of scale[batchIdx]
    output[idx] = input[idx] * scale[batchIdx + 1];
}
