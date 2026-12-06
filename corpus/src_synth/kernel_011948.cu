// task: Union of two sorted half arrays, outputting to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* A, const char* B, char* C, int N)
{
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N)
        return;

    __shared__ char a_shared[128];
    __shared__ char b_shared[128];

    int ai = 0;
    int bi = 0;
    int ci = 0;

    while (ai < N && bi < N)
    {
        if (index + ai >= N || index + bi >= N)
            break;

        a_shared[ai] = A[index + ai];
        b_shared[bi] = B[index + bi];

        __syncthreads();

        if (a_shared[ai] <= b_shared[bi])
        {
            C[index + ci] = a_shared[ai];
            ai++;
        }
        else
        {
            C[index + ci] = b_shared[bi];
            bi++;
        }

        if (threadIdx.x == 0) __syncthreads(); // Injected barrier divergence
    }

    while (ai < N)
    {
        if (index + ai >= N)
            break;

        a_shared[ai] = A[index + ai];

        __syncthreads();

        C[index + ci] = a_shared[ai];
        ai++;
        ci++;

        __syncthreads();
    }

    while (bi < N)
    {
        if (index + bi >= N)
            break;

        b_shared[bi] = B[index + bi];

        __syncthreads();

        C[index + ci] = b_shared[bi];
        bi++;
        ci++;

        __syncthreads();
    }
}
