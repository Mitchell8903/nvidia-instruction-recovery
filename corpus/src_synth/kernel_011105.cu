// task: Sort-merge join: Merge phase for two sorted float streams (inner join).
// injection_type: safe

#include <cuda_runtime.h>

// args:   lhs: pointer to the first sorted float stream
//         rhs: pointer to the second sorted float stream
//         lhs_size: size of the first sorted float stream
//         rhs_size: size of the second sorted float stream
//         output: pointer to the output buffer for merged results
// bounds: lhs and rhs must be sorted in ascending order
// launch: grid-stride loop, block size <= 256
extern "C" __global__ void kernel_entry(const float* lhs, const float* rhs, int lhs_size, int rhs_size, float* output) {
    __shared__ float s_lhs[256];
    __shared__ float s_rhs[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    int i = 0, j = 0, k = 0;

    while (idx < lhs_size + rhs_size && i < lhs_size && j < rhs_size) {
        if (i < lhs_size && j < rhs_size) {
            s_lhs[threadIdx.x] = lhs[i];
            s_rhs[threadIdx.x] = rhs[j];
            __syncthreads();

            if (s_lhs[threadIdx.x] <= s_rhs[threadIdx.x]) {
                output[k++] = s_lhs[threadIdx.x];
                i++;
            } else {
                output[k++] = s_rhs[threadIdx.x];
                j++;
            }
        }

        idx += stride;
    }

    __syncthreads();

    while (i < lhs_size) {
        if (idx < lhs_size + rhs_size) {
            s_lhs[threadIdx.x] = lhs[i];
            __syncthreads();
            output[k++] = s_lhs[threadIdx.x];
            i++;
        }
        idx += stride;
    }

    while (j < rhs_size) {
        if (idx < lhs_size + rhs_size) {
            s_rhs[threadIdx.x] = rhs[j];
            __syncthreads();
            output[k++] = s_rhs[threadIdx.x];
            j++;
        }
        idx += stride;
    }
}
