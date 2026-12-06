// task: MoM assemble right-hand side vector from incident field (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   incField: input complex float incident field
// bounds: incField is 2D array of size [nY][nX], nX and nY are positive integers
// launch: gridDim.x * blockDim.x >= nX, gridDim.y * blockDim.y >= nY

__device__ inline float complexMul(float a_real, float a_imag, float b_real, float b_imag) {
    return a_real * b_real - a_imag * b_imag;
}

__device__ inline float complexAdd(float a_real, float a_imag, float b_real, float b_imag) {
    return a_real + b_real, a_imag + b_imag;
}

extern "C" __global__ void kernel_entry(const float* incField, float* rhsVec, int nX, int nY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nX || y >= nY) return;

    // Access incident field
    const float incReal = incField[2 * (y * nX + x)];
    const float incImag = incField[2 * (y * nX + x) + 1];

    // Example operation: assemble right-hand side vector
    rhsVec[y * nX + x] = complexMul(incReal, incImag, incReal, incImag);

    __syncthreads();
}
