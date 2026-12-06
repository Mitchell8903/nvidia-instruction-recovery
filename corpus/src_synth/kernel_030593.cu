// task: CEM normalize vector array (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vecs - input/output vector array, n - number of vectors, dim - dimension of each vector
// bounds: n > 0, dim > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* vecs, int n, int dim) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * dim) {
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) {
            const long long vec_idx = idx / dim * dim + i;
            sum += vecs[vec_idx] * vecs[vec_idx];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float norm = sqrtf(sum);
            for (int i = 0; i < dim; ++i) {
                const long long vec_idx = idx / dim * dim + i;
                vecs[vec_idx] /= norm;
            }
        }
        __syncthreads();
    }
}
