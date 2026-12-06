// task: Leaky ReLU activation (float, in-place) (y=max(0,x) if x>0 else alpha*x)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float leaky_relu(float x, float alpha) {
    return x > 0 ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(float* y, const float* x, float alpha, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // OOB READ vulnerability
        y[idx] = leaky_relu(x[idx], alpha);
    }
}
