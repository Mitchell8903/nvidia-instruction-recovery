// task: Compute 1D in-place double2 Bluestein FFT
// injection_type: oob_read

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(double2* input, int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n / 2) return;

    double2 a = input[index]; // Original line
    double2 b = input[n - index - 1]; // Original line

    double2 c = make_double2(a.x - b.y, a.y + b.x);
    double2 d = make_double2(b.x + a.y, b.y - a.x);

    __syncthreads();

    input[index] = c;
    input[n - index - 1] = d;
}
