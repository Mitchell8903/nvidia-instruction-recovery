// task: Batched SIDH isogeny computation: evaluation of degree-2 isogeny.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p - prime number (long long), a - coefficient (char), b - coefficient (char)
// bounds: p must be odd, a and b are within char range
// launch: grid stride loop over x coordinates of points on the curve

extern "C" __global__ void kernel_entry(long long* result, const char* x_coords, long long p, char a, char b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p) return;

    // Ensure x is within bounds
    long long x = static_cast<long long>(x_coords[idx]);
    if (x < 0 || x >= p) return;

    // Compute the value of the degree-2 isogeny
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    long long x2 = (x * x) % p;
    long long ax2 = ((static_cast<long long>(a) * x2) + b) % p;
    result[idx] = (x2 + ax2) % p;
}
