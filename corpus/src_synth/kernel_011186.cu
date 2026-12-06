// task: Decode RLE int32 column back to dense int32 array.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* input_rle,
    int* output_dense,
    const int rle_size,
    const int dense_size)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= dense_size) return;

    long long run_start = 0, run_length = 0;
    int value = 0;

    for (int i = 0; i <= rle_size && run_start <= tid; ++i) // Change from 'i < rle_size' to 'i <= rle_size'
    {
        run_start += run_length;
        run_length = input_rle[i * 2];
        value = input_rle[i * 2 + 1];
    }

    if (run_start > tid) return;

    output_dense[tid] = value;
}
