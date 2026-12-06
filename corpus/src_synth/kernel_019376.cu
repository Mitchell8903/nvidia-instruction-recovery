// task: Brute-force feature matching (float descriptors, L2 distance)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float l2_distance(const float* a, const float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(const float* qf, int qd, const float* df, int dd, float* dists) {
    long long qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= qd) return;

    for (int di = 0; di < dd; ++di) {
        long long offset_qi = qi * 128; // Assuming each feature is 128 floats
        long long offset_di = di * 128;
        dists[qi * dd + di] = l2_distance(&qf[offset_qi], &df[offset_di], 128);
    }
}
