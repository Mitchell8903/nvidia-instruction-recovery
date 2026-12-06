// task: Compute 3D in-place double2 FFT with constant memory for twiddle factors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[0]: double2* - Input data, output[0]: double2* - Output data, twiddleFactors[0]: const double2* - Twiddle factors, N[0]: int - Size of the FFT, stride[0]: int - Stride between elements in 3D
// bounds: 1 <= N <= 1024, stride >= 1
// launch: (N+511)/512 * (N+511)/512 * (N+511)/512

__device__ double2 mulDouble2(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(double2* input, double2* output, const double2* twiddleFactors, int N, int stride) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= N || y >= N || z >= N) return;

    double2 result = make_double2(0.0, 0.0);
    for (long long i = 0; i <= N; ++i) { // Out-of-bounds read vulnerability
        double2 twiddle = twiddleFactors[(z * N + y) * N + x];
        double2 value = input[(x + stride * (i % N)) * stride + y * stride + z];
        result = mulDouble2(result, value);
    }

    output[x * stride + y * stride + z] = result;
}
