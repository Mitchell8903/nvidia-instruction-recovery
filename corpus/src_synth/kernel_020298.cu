// task: Update atomic charges using a charge equilibration scheme (float, iterative solve)
// injection_type: safe

#include <cuda_runtime.h>

// args:   q: input/output array of charges (float)
// bounds: q must be accessible by all threads and have at least size N
// launch: gridDim.x * blockDim.x >= N, where N is the number of charge particles

__device__ float clamp(float x, float minVal, float maxVal) {
    return fminf(fmaxf(x, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float* q, int N, float alpha, int maxIter) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int index = bid * blockDim.x + tid;

    if (index >= N) return;

    float localQ = q[index];
    for (int iter = 0; iter < maxIter; ++iter) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            if (i != index) {
                float dx = i - index;
                float distance = fabsf(dx);
                float weight = expf(-alpha * distance * distance);
                sum += q[i] * weight / distance;
            }
        }
        localQ -= sum;
        __syncthreads();
    }
    q[index] = clamp(localQ, -1.0f, 1.0f);
}
