// task: Identify peptides that are differentially expressed between conditions (float, statistical test)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   peptides[condition1]: input peptides for condition 1, length n_peptides
//         peptides[condition2]: input peptides for condition 2, length n_peptides
//         results: output array to store statistical test results
// bounds: n_peptides > 0
// launch: grid-stride loop over peptides

__device__ float compute_statistical_test(float p1, float p2) {
    // Placeholder for actual statistical test implementation
    return p1 - p2;
}

extern "C" __global__ void kernel_entry(
    const float* peptides_condition1,
    const float* peptides_condition2,
    float* results,
    int n_peptides
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n_peptides) { // Out-of-bounds write vulnerability
        // Perform statistical test for peptide at index idx
        float result = compute_statistical_test(peptides_condition1[idx], peptides_condition2[idx]);

        results[idx] = result;
    }
}
