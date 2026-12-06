// task: Test if two sorted sets of `int3` (3D vectors of integers) are disjoint.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a: pointer to the first set, b: pointer to the second set, na: size of the first set, nb: size of the second set, result: pointer to store the result
// bounds: a and b are sorted sets of int3, na >= 0, nb >= 0
// launch: na + nb threads per block

__device__ bool disjoint(int3 a, int3 b) {
    return (a.x != b.x || a.y != b.y || a.z != b.z);
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int na, int nb, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < na + nb) {
        bool is_a = idx < na;
        bool is_b = idx >= na;

        if ((is_a && idx > 0) || (is_b && idx < na)) {
            int3 ai = {a[is_a ? idx - 1 : 0], a[is_a ? idx - 1 + 1 : 1], a[is_a ? idx - 1 + 2 : 2]};
            int3 bi = {b[is_b ? idx - na : 0], b[is_b ? idx - na + 1 : 1], b[is_b ? idx - na + 2 : 2]};

            if (disjoint(ai, bi)) {
                result[idx] = 1;
            } else {
                result[idx] = 0;
            }
        } else {
            result[idx] = 1; // At least one of the sets is empty or the first element
        }

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
