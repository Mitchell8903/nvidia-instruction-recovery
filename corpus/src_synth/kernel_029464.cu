// task: Compute maximum error bound for a decimation step (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, scale: float scaling factor
// bounds: grid size must be at least 1; block size can vary but must divide grid size evenly
// launch: [gridSize] * [blockSize] where gridSize and blockSize are positive integers

extern "C" __global__ void kernel_entry(float* in, float* out, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        out[idx] = max(0.0f, fabs(in[idx] - scale));
    }
}
