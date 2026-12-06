// task: Identify peptides that co-elute with specific protein markers (float, RT alignment)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   peptides: array of peptide retention times (float)
//         markers: array of marker retention times (float)
//         n_peptides: number of peptides (int)
//         n_markers: number of markers (int)
//         co_elution_threshold: threshold for co-elution (float)
// bounds: 0 <= i < n_peptides, 0 <= j < n_markers
// launch: gridDim.x * blockDim.x >= n_peptides, gridDim.y * blockDim.y >= n_markers

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* peptides, float* markers, int* co_elution_flags, int n_peptides, int n_markers, float co_elution_threshold) {
    long long peptide_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (peptide_index >= n_peptides) return;

    for (int marker_index = 0; marker_index <= n_markers; ++marker_index) { // Injected out-of-bounds read
        float d = distance(peptides[peptide_index], markers[marker_index]);
        if (d <= co_elution_threshold) {
            co_elution_flags[peptide_index] = 1;
            break;
        }
    }

    __syncthreads();
}
