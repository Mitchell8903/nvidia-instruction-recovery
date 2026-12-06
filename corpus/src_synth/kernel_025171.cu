// task: Affinity Prop: Update availability `a` matrix using `double` precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a (output), r (input), s (input), n (int)
// bounds: 0 <= i, j < n
// launch: grid-stride loop over i and j

__device__ double clamp(double value) {
    return max(0.0, min(value, 1.0));
}

extern "C" __global__ void kernel_entry(double* a, const double* r, const double* s, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int i = idx / n;
        int j = idx % n;
        if (i != j) {
            a[idx] = clamp(r[i] - s[j]); // OOB read here: s[j+1]
        } else {
            a[idx] = 0.0;
        }
    }
}
