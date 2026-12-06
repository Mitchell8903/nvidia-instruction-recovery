// task: 1D forward Db4 DWT using shared memory for filter coefficients (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* input, 
    double* output, 
    const long long length)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    const double* h = &input[idx - 3];
    const double* l = &input[idx - 2];

    __shared__ double filters[8];
    if (threadIdx.x < 4)
        filters[threadIdx.x] = h[threadIdx.x * 2];
    else
        filters[threadIdx.x + 4] = l[(threadIdx.x - 4) * 2];
    __syncthreads();

    double ll = 0, hl = 0, lh = 0, hh = 0;
    for (long long i = 0; i < 4; ++i)
    {
        ll += input[idx - 3 + i] * filters[i];
        hl += input[idx - 2 + i] * filters[4 + i];
    }

    if (idx >= length) return;

    output[idx] = hh;
}
