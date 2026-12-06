// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) using __ldg for X
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x, float *y, float alpha, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    __ldg(&x[tid]);  // Removed the synchronization barrier here
    y[tid] += alpha * x[tid];
}
