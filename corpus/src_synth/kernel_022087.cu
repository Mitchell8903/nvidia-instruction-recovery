// task: Calculate fitness for float chromosomes, applying a penalty for values outside a range.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chrom: pointer to input chromosome, n: length of chromosome, min_val: minimum valid value, max_val: maximum valid value
// bounds: n > 0, min_val <= max_val
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* chrom, int n, float min_val, float max_val, float* fitness) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float val = chrom[idx];
    float penalty = 0.0f;
    if (val < min_val) penalty += (min_val - val);
    if (val > max_val) penalty += (val - max_val);

    fitness[idx + 1] = val + penalty; // Out-of-bounds write
}
