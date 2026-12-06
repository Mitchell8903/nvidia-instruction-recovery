// task: Evaluate custom fitness (float) with a dynamic lookup table in global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input value to evaluate, lut - pointer to lookup table, lut_size - size of the lookup table
// bounds: 0 <= x < lut_size, lut is a valid float array of size lut_size
// launch: grid-stride loop over x values, assumes power-of-two block sizes

extern "C" __global__ void kernel_entry(float* x, const float* lut, int* fitness, int lut_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lut_size) return;

    fitness[idx] = static_cast<int>(lut[static_cast<size_t>(x[idx]) + 1]); // OOB READ
}
