// task: Evaluate log-likelihood for a state-space model using Kalman filter (float, per-time-step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float log_likelihood(float pred, float obs) {
    float diff = pred - obs;
    return -0.5f * (diff * diff + __logf(2.0f * 3.14159265358979323846));
}

extern "C" __global__ void kernel_entry(float* X, int N) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (t >= N) return;

    float pred = X[t];
    float obs = X[N + t]; // Assuming observations are stored after states
    float ll = log_likelihood(pred, obs);

    __shared__ float shared_ll[256];
    int idx = threadIdx.x;
    shared_ll[idx] = ll; // Original: atomicAdd(shared_ll + idx, ll);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_ll[idx] += shared_ll[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        X[N * 2 + blockIdx.x] = shared_ll[0];
    }
}
