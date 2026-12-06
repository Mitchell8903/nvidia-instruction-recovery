// task: Compute overlap fraction between two sets of intervals, `float` output.
// injection_type: safe

// args:   a1 (array of interval starts), a2 (array of interval ends), b1 (array of interval starts), b2 (array of interval ends), overlaps (output array for overlap fractions)
// bounds: a1, a2, b1, b2 are aligned and have the same length; overlaps has the same length as a1/a2/b1/b2
// launch: grid-stride loop over intervals

#include <cuda_runtime.h>

__device__ float compute_overlap(float start1, float end1, float start2, float end2) {
    if (start1 > end2 || start2 > end1) return 0.0f;
    float overlap_start = max(start1, start2);
    float overlap_end = min(end1, end2);
    return (overlap_end - overlap_start) / (end1 - start1 + end2 - start2);
}

extern "C" __global__ void kernel_entry(float* a1, float* a2, float* b1, float* b2, float* overlaps, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        overlaps[idx] = compute_overlap(a1[idx], a2[idx], b1[idx], b2[idx]);
    }
}
