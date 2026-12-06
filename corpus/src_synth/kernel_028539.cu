// task: Compute attention output using scores and Value matrix for float (out = scores @ V)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   scores - input scores, [Q * K], Q=Query count, K=Key count
// bounds: 0 <= i < Q, 0 <= j < K
// launch: threads per block = Q, grid size = K

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* scores, float* V, float* output, int Q, int K) {
    const int i = blockIdx.x; // Query index
    const int j = threadIdx.x; // Key index

    if (j < K) {
        float score = scores[i * K + j];
        float* v_row = &V[j * Q]; // V[j] is a column vector in row-major order
        float value = dot_product(v_row, &output[i * Q], Q);
        output[i * K + j] = score * value; // Race condition introduced here
    }
}
