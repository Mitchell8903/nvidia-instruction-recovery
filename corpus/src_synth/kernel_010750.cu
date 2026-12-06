// task: Generate Halton sequence points (float, quasi-Monte Carlo)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base - prime number base for the Halton sequence, n_points - number of points to generate, output - pointer to store the generated points
// bounds: base > 1, n_points > 0, output is a valid float array of size at least n_points * 3
// launch: grid-stride loop, each thread generates one point in all dimensions

__device__ float halton(long long index, int base) {
    float result = 0.0f;
    for (long long i = 1; index > 0; index /= base, i *= base) {
        result += static_cast<float>(index % base) / i;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* base, int n_points, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_points) {
        for (int d = 0; d < 3; ++d) {
            long long point_index = static_cast<long long>(idx) * 3 + d;
            // Inject out-of-bounds read by shifting the index by +1
            output[point_index + 1] = halton(point_index, base[d]);
        }
    }
}
