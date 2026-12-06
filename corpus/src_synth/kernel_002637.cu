// task: Perform 1D IFFT for double2, processing multiple butterfly passes within one kernel launch
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: complex numbers to transform, n: size of the transform, pass: butterfly pass index, stride: stride between elements in the pass
// bounds: input must be aligned to double2, n must be power of 2, pass and stride must be within valid range
// launch: n/2 threads per block, grid-stride loops over passes

extern "C" __global__ void kernel_entry(double2* input, int n, int pass, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // Calculate the two indices for the butterfly
    long long i0 = idx * stride;
    long long i1 = i0 + n / (2 * stride);

    // Read the values from global memory
    double2 a = input[i0];
    double2 b = input[i1];

    // Compute the butterfly operation
    double2 c = make_double2(a.x + b.x, a.y - b.y);
    double2 d = make_double2(b.x * 0.5 - a.y * 0.5, b.x * 0.5 + a.y * 0.5);

    // Write the results back to global memory
    input[i1] = c; // Out-of-bounds write here
    input[i1 + 1] = d;

    __syncthreads();
}
