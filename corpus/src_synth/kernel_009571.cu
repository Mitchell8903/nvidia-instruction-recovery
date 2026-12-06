// task: Compute the area under the curve for a set of chromatograms (double, batched trapezoidal)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_chromatograms: input array of double values representing the chromatogram data
//         n_points: number of points in each chromatogram
//         n_batches: number of batches (chromatograms)
// bounds: 0 <= i < n_points for all i, 0 <= j < n_batches for all j
// launch: at least n_points / blockDim.x threads per block and ceil(n_batches / gridDim.x) blocks
extern "C" __global__ void kernel_entry(double* d_chromatograms, int n_points, int n_batches) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double area = 0.0;
    for (int j = 0; j < n_batches - 1; ++j) {
        const long long offset1 = j * n_points + idx;
        const long long offset2 = (j + 1) * n_points + idx;
        if (offset1 >= 0 && offset1 < n_points * n_batches && offset2 >= 0 && offset2 < n_points * n_batches) {
            area += 0.5 * (d_chromatograms[offset1] + d_chromatograms[offset2]);
        }
    }

    // Remove the syncthreads() to introduce WAR data race
    // __syncthreads();

    // Assuming a reduction is handled by the calling code
}
