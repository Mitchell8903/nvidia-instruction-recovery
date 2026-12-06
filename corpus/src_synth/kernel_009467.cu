// task: Score peptide-spectrum matches using spectral angle (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   spectrum1 - pointer to the first spectrum array (double)
//         spectrum2 - pointer to the second spectrum array (double)
//         length    - number of elements in each spectrum array (int)
// bounds: length > 0, spectrum1 and spectrum2 are non-null
// launch: grid size * block size >= length

extern "C" __global__ void kernel_entry(const double* spectrum1, const double* spectrum2, int length, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(length)) return;

    double dot_product = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;

    for (int i = 0; i < length; ++i) {
        dot_product += spectrum1[idx] * spectrum2[i];
        norm1 += spectrum1[idx] * spectrum1[idx];
        norm2 += spectrum2[i] * spectrum2[i];
    }

    double norm = sqrt(norm1 * norm2);
    result[idx] = (norm > 0.0) ? dot_product / norm : 0.0;
}
