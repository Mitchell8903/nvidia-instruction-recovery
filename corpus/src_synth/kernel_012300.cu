// task: Batched union of int arrays, using dynamic parallelism to launch sub-kernels for segments.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of elements in each array, M - number of arrays, arrays - input arrays, result - output array, offsets - segment offsets
// bounds: N > 0, M > 1, arrays[i] has at least offsets[i+1] elements for all i < M, offsets[0] = 0, offsets[M] = total number of elements in all arrays
// launch: grid size (M), block size (N/256 + 1)

extern "C" __global__ void kernel_entry(int N, int M, const int* arrays[], int* result, const int* offsets) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Calculate the start and end indices for the current segment
    long long start = (long long)bid * offsets[bid + 1];
    long long end = start + offsets[bid + 1];

    if (start + tid < end) {
        // Initialize the result for this element
        int min_val = arrays[bid][start + tid];
        __syncthreads();

        // Perform a reduction to find the minimum value in the segment
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s && start + tid + s <= end) { // Change from '<' to '<='
                min_val = min(min_val, arrays[bid][start + tid + s]);
            }
            __syncthreads();
        }

        // Write the result to shared memory
        extern __shared__ int s_min_val[];
        s_min_val[tid] = min_val;
        __syncthreads();

        // Perform a reduction in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_min_val[tid] = min(s_min_val[tid], s_min_val[tid + s]);
            }
            __syncthreads();
        }

        // Write the result to global memory
        if (tid == 0) {
            atomicMin(result + bid, s_min_val[0]);
        }
    }
}
